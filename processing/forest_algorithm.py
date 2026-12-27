"""Processing algorithm: forest inventory from a point cloud.

``aeriallidar:forestinventory`` segments the individual trees of a forest
point cloud (tripod or mobile scanner), measures their stems
and writes the inventory: the point cloud with a tree number on every
point, the trees with their diameter, height and crown, the stand figures,
terrain, surface and canopy rasters, and a report.

This file is the QGIS side: it reads the parameters, has the licence of the
forest engine accepted, installs the engine at the first run
(utils/forest_engine.py), starts the worker process
(tools/forest_worker.py) in the Python environment of the classifiers,
follows its progress, stops it on Cancel and loads the results. The forest
tools themselves are in the engine, which the plugin does not contain
(core/forest_config.py).

One run at a time: the worker holds the GPU, so the run waits for a
classification of the plugin under way in this QGIS session, and a
classification started meanwhile waits for it (core/run_lock.py).
"""
import collections
import contextlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from qgis.core import (
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsGeometry,
    QgsLayerTree,
    QgsLayerTreeLayer,
    QgsMessageLog,
    QgsPointCloudDataProvider,
    QgsPointCloudLayer,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingOutputFile,
    QgsProcessingOutputHtml,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsReadWriteContext,
)
from qgis.PyQt.QtCore import QCoreApplication, QEvent, QObject, Qt, QThread, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtXml import QDomDocument

from ..config import PLUGIN_NAME, PLUGIN_VERSION
from ..core import forest_config
from ..utils.compat import scoped_enum
from .tool_common import (
    POINT_CLOUD_FILTER, force_layer_name, full_path, geopackage_layers as _layer_names, las_header_crs,
    place_in_group, point_cloud_file, refuse_without_nvidia, register_point_cloud_output,
)

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _NUMBER_DOUBLE = _Qgis.ProcessingNumberParameterType.Double
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
except AttributeError:
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _NUMBER_DOUBLE = scoped_enum(QgsProcessingParameterNumber, "Type", "Double")

_WARNING = scoped_enum(_Qgis, "MessageLevel", "Warning")
_BLOCKING = scoped_enum(Qt, "ConnectionType", "BlockingQueuedConnection")
_QUEUED = scoped_enum(Qt, "ConnectionType", "QueuedConnection")
_DEFERRED_DELETE = scoped_enum(QEvent, "Type", "DeferredDelete")
_INDEXED = scoped_enum(QgsPointCloudDataProvider, "PointCloudIndexGenerationState", "Indexed")
_INDEXING = scoped_enum(QgsPointCloudDataProvider, "PointCloudIndexGenerationState", "Indexing")
# QGIS lets go of the file of a removed layer when the layer is deleted,
# which for some providers (the CSV tables) happens at the next turn of the
# event loop: measured at once for GeoPackage and GeoTIFF layers and one
# turn later for CSV layers, on QGIS 3.44 and 4.2. A run started from another
# thread waits this long for the files of the released layers.
RELEASE_WAIT_S = 10.0
WORKER = Path(__file__).resolve().parent.parent / "tools" / "forest_worker.py"
DEVICES = ("auto", "cuda", "cpu")
# (value given to the engine, label)
UNITS = ((None, "From the CRS of the point cloud"), ("m", "Metres"),
         ("ft", "International feet"), ("us-ft", "US survey feet"))
# Once the worker writes the outputs, Cancel lets the engine stop by itself
# (it removes what it staged and leaves the previous results as they were).
# It is ended from outside only when it has not stopped after this long.
PRODUCTS_GRACE_S = 90.0
# (key in the worker's result, suffix of the file)
PRODUCTS = (("laz", "_trees.laz"), ("gpkg", "_trees.gpkg"), ("csv", "_trees.csv"),
            ("stand", "_stand.csv"), ("dtm", "_dtm.tif"), ("dsm", "_dsm.tif"),
            ("chm", "_chm.tif"), ("report", "_report.html"), ("run", "_run.json"))
NOT_READY = (
    "{label}: not available yet. This version measures trees from tripod (TLS) and mobile "
    "or handheld (MLS) scans; drone and airborne scans are coming. Nothing was run.")
PLATFORM_MISSING = ("Choose the platform the point cloud was scanned from (TLS or MLS): "
                    "the tool has no default for it.")
INSIDE_NEEDS_BOUNDARY = (
    "'Process only the points inside the plot boundary' is ticked, but no plot boundary is "
    "given. Give the boundary (one polygon), or untick the box to process the whole file. "
    "Nothing was run.")
LICENCE_MISSING = (
    "Read the licence of the forest engine in the description of the tool (the ? button), "
    "then tick 'I accept the licence of the forest engine'. It is asked once on this "
    "computer. Nothing was downloaded or run.")
NOTHING_TICKED = (
    "No result is ticked: tick at least one of the results to write (point cloud, trees "
    "and stems, crowns, canopy height, terrain and surface, stand figures and report). "
    "Nothing was run.")
# (parameter, product key of core/forest_config.PRODUCTS, label)
WRITE_PARAMETERS = (
    ("WRITE_POINT_CLOUD", "cloud", "Write the point cloud with tree numbers (_trees.laz)"),
    ("WRITE_TREES", "trees",
     "Write the trees and stems: position, DBH, height (_trees.gpkg layers trees and "
     "stem_circles, _trees.csv)"),
    ("WRITE_CROWNS", "crowns",
     "Write the crowns with their area and volume (_trees.gpkg layer crowns)"),
    ("WRITE_CHM", "chm", "Write the canopy height raster (_chm.tif)"),
    ("WRITE_TERRAIN", "terrain", "Write the terrain and surface rasters (_dtm.tif, _dsm.tif)"),
    ("WRITE_REPORT", "report", "Write the stand figures and the report (_stand.csv, "
                               "_report.html)"),
)


def product_names(name: str) -> dict:
    """{key: file name} of the products of a run named ``name``."""
    return {key: f"{name}{suffix}" for key, suffix in PRODUCTS}


def file_stem(path) -> str:
    """Name of a point cloud without its extension (".copc.laz" included)."""
    name = Path(path).name
    for ending in (".copc.laz", ".laz", ".las"):
        if name.lower().endswith(ending):
            return name[: -len(ending)]
    return Path(path).stem


def replaceable(path) -> bool:
    """False when ``path`` exists and cannot be replaced now (open in a program)."""
    path = Path(path)
    if not path.exists():
        return True
    try:
        os.rename(path, path)
    except OSError:
        return False
    return True


def wkt1(crs) -> str:
    """The CRS as WKT 1 (the form a LAS file and a GeoPackage store)."""
    try:
        variant = _Qgis.CrsWktVariant.Wkt1Gdal
    except AttributeError:
        variant = QgsCoordinateReferenceSystem.WKT1_GDAL
    return crs.toWkt(variant)


def epsg_of(crs):
    """The EPSG code of ``crs`` (None when it has none)."""
    authority = (crs.authid() or "").upper()
    if authority.startswith("EPSG:") and authority[5:].isdigit():
        return int(authority[5:])
    return None


def folder_listing(folder) -> set:
    """Names directly inside ``folder`` (empty when it does not exist)."""
    try:
        return set(os.listdir(folder))
    except OSError:
        return set()


def restore_folder(folder, name: str, before: set) -> list:
    """Put ``folder`` back as it was before a run that was ended from
    outside, from what the engine left: its staging folder is removed, the
    previous results it had moved aside are moved back, and a new result
    that had no previous version is removed. Returns the names that still
    differ from ``before`` (empty when the folder is as it was).

    A previous result that cannot be moved back (its place is held by a
    program) stays in its ``.previous_`` folder, which is then kept: it is
    the only copy left."""
    folder = Path(folder)
    planned = set(product_names(name).values())
    for entry in sorted(folder_listing(folder) - before):
        path = folder / entry
        if entry.startswith(".previous_") and path.is_dir():
            for kept in list(path.iterdir()):
                try:
                    os.replace(kept, folder / kept.name)
                except OSError:
                    _LOG.warning("A previous result could not be put back: %s", kept)
            try:
                path.rmdir()                # only when everything was put back
            except OSError:
                _LOG.warning("Previous results kept for recovery in %s", path)
    for entry in sorted(folder_listing(folder) - before):
        path = folder / entry
        if entry.startswith(".staging_") and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif entry in planned and path.is_file():
            try:
                path.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
    return sorted(folder_listing(folder) ^ before)


def horizontal_part(crs):
    """The horizontal CRS of a compound CRS (``crs`` itself otherwise)."""
    try:
        part = crs.horizontalCrs()
        if part.isValid():
            return part
    except AttributeError:
        _LOG.debug("This QGIS does not split a compound CRS", exc_info=True)
    return crs


def engine_code_problem(code, crs) -> str:
    """What is wrong with the EPSG code the engine uses for the results
    (``code``) when the coordinates are in ``crs`` (as QGIS reads the same
    header): "" (nothing), "missing" (no code: the rasters and the
    GeoPackage are written without a CRS) or "wrong" (a code that is not
    the one of the coordinates).

    The forest engine (1.5.0 and 1.5.1) labels its rasters and its
    GeoPackage with an EPSG code only, the last one written in the WKT of
    the file. A WKT
    without codes gives none; a compound CRS without a code of its own
    gives the code of its vertical part."""
    if not crs.isValid():
        return ""
    if not code:
        return "missing"
    good = {epsg_of(crs), epsg_of(horizontal_part(crs))} - {None}
    return "" if int(code) in good else "wrong"


# Processing keeps only a weak reference to the post-processor of a layer,
# and a run started with processing.run() works on a copy of the algorithm
# that is gone before the layers are loaded: the post-processors of the
# last runs are kept here.
_KEPT_POST_PROCESSORS = collections.deque(maxlen=64)


class _SetCrs(QgsProcessingLayerPostProcessorInterface):
    """Gives a loaded result layer the CRS of the point cloud, then runs
    the layer's own post-processor."""

    def __init__(self, crs, then=None):
        super().__init__()
        self.crs = QgsCoordinateReferenceSystem(crs)
        self.then = then
        _KEPT_POST_PROCESSORS.append(self)

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        try:
            if self.crs.isValid():
                layer.setCrs(self.crs)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        if self.then is not None:
            self.then.postProcessLayer(layer, context, feedback)


def index_pending(layer) -> bool:
    """True for a point cloud layer whose display index QGIS has still to
    build or is building (LAS and LAZ files; a COPC file has its own)."""
    try:
        if not isinstance(layer, QgsPointCloudLayer) or layer.providerType() != "pdal":
            return False
        provider = layer.dataProvider()
        return provider is not None and provider.indexingState() != _INDEXED
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return False


class _KeptForQgis(QObject):
    """A point cloud layer taken out of the project while QGIS has still
    to build its display index.

    QGIS builds one index at a time and keeps the layers that wait in a
    list of its own. A layer deleted while it waits stays in that list, and
    QGIS crashes when the index before it ends (seen on QGIS 3.44 and 4.2,
    also when the layer is removed by hand). A layer deleted while its own
    index is built stops the list: the layers behind it are never shown.

    The layer is therefore kept here, out of the project and without a hold
    on its file, until QGIS has finished with its index, and deleted then.
    It belongs to the project object, which deletes it when QGIS closes."""

    def __init__(self, layer, owner):
        super().__init__(owner)
        layer.setParent(self)
        self._layer = layer
        layer.dataProvider().indexGenerationStateChanged.connect(self._changed)

    def _changed(self, *_args):
        try:
            if self._layer.dataProvider().indexingState() == _INDEXING:
                return
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        # After QGIS has finished what it is doing with the layer.
        self.deleteLater()


class _Layers(QObject):
    """The layers of a previous run, taken out of the project so that their
    files can be replaced, and put back when the run did not replace them.
    Lives in the thread of the QGIS window; the run asks from its own
    thread and waits for the layers to be released."""

    ask_release = pyqtSignal()
    ask_restore = pyqtSignal()

    def __init__(self, project):
        super().__init__(QgsApplication.instance())
        self.project = project
        self.files = []
        self.removed = []           # one record per layer: see _state_of
        self._relations = []
        self._refusal = ""
        self.ask_release.connect(self._release, _BLOCKING)
        self.ask_restore.connect(self._restore, _QUEUED)

    def _here(self) -> bool:
        return QThread.currentThread() == self.thread()

    def release(self, files) -> int:
        """Take the layers that show ``files`` out of the project; returns
        how many. Returns once it is done, from any thread. Raises
        QgsProcessingException, with no layer removed, when one of them is
        being edited (its unsaved edits would be lost)."""
        self.files = [os.path.normcase(os.path.abspath(str(path))) for path in files]
        if self._here():
            self._release()
            # No event loop turns while this thread runs the tool: the
            # removed layers are deleted now, which frees their files.
            QCoreApplication.sendPostedEvents(None, _DEFERRED_DELETE)
        else:
            self.ask_release.emit()
        if self._refusal:
            raise QgsProcessingException(self._refusal)
        return len(self.removed)

    def restore(self) -> None:
        """Put the released layers back (from any thread; done by the window)."""
        if not self.removed:
            self.deleteLater()
        elif self._here():
            self._restore()
        else:
            self.ask_restore.emit()

    def forget(self) -> None:
        """The files were replaced and their new layers are loaded."""
        self.removed = []
        self._relations = []
        self.deleteLater()

    def _xml_context(self):
        context = QgsReadWriteContext()
        try:
            context.setTransformContext(self.project.transformContext())
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        return context

    def _state_of(self, layer, root, context) -> dict:
        """What brings ``layer`` back as it is: its definition (style,
        labels, id, CRS) and its places in the layer tree (group by names,
        position, visibility). Without them it comes back as a new layer."""
        state = {"source": layer.source(), "name": layer.name(),
                 "provider": layer.providerType(), "kind": type(layer), "xml": None,
                 "places": []}
        try:
            document = QDomDocument("forest-result")
            element = document.createElement("maplayer")
            document.appendChild(element)
            if layer.writeLayerXml(element, document, context):
                state["xml"] = document
            for node in root.findLayers():
                if node.layerId() != layer.id():
                    continue
                parent = node.parent()
                path, group = [], parent
                while group is not None and group is not root and group.parent() is not None:
                    path.insert(0, group.name())
                    group = group.parent()
                saved = QDomDocument("forest-result-tree")
                holder = saved.createElement("saved-tree")
                saved.appendChild(holder)
                node.writeXml(holder, context)
                state["places"].append((path, parent.children().index(node), saved))
        except Exception:
            _LOG.debug("The state of a result layer could not be saved", exc_info=True)
            state["xml"], state["places"] = None, []
        return state

    def _release(self):
        wanted = set(self.files)
        saved, gone, waiting = [], [], []
        self._refusal = ""
        try:
            context = self._xml_context()
            root = self.project.layerTreeRoot()
            for layer in list(self.project.mapLayers().values()):
                source = (layer.source() or "").split("|")[0]
                if source.lower().startswith("file:"):
                    source = QUrl(source.split("?")[0]).toLocalFile()
                if not source or os.path.normcase(os.path.abspath(source)) not in wanted:
                    continue
                if getattr(layer, "isEditable", lambda: False)():
                    self._refusal = (
                        f"The layer '{layer.name()}' of the previous results is being edited. "
                        "Save or discard its edits, then run the tool again. Nothing was run "
                        "and no layer was removed.")
                    return
                saved.append(self._state_of(layer, root, context))
                gone.append(layer.id())
                if index_pending(layer):
                    waiting.append(layer)
            # QGIS drops a relation when one of its layers goes.
            try:
                self._relations.extend(
                    relation for relation in
                    self.project.relationManager().relations().values()
                    if relation.referencingLayerId() in gone
                    or relation.referencedLayerId() in gone)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self.removed.extend(saved)
            for layer in waiting:
                # Out of the project, and kept until QGIS has finished with
                # its index: see _KeptForQgis.
                layer_id = layer.id()
                try:
                    kept = self.project.takeMapLayer(layer)
                    if kept is not None:
                        _KeptForQgis(kept, self.project)
                        gone.remove(layer_id)
                except Exception:
                    _LOG.debug("Ignored non-fatal error", exc_info=True)
            if gone:
                self.project.removeMapLayers(gone)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    @staticmethod
    def _group(root, path):
        """The group of the layer tree named by ``path`` (names from the
        top), or the top when it is no longer there."""
        group = root
        for name in path:
            found = None
            for child in group.children():
                if QgsLayerTree.isGroup(child) and child.name() == name:
                    found = child
                    break
            if found is None:
                return root
            group = found
        return group

    def _restore(self):
        removed, self.removed = self.removed, []
        context = self._xml_context()
        root = self.project.layerTreeRoot()
        placed, plain = [], []
        for state in removed:
            try:
                kind, source = state["kind"], state["source"]
                layer = kind(source, state["name"], state["provider"])
                full = False
                if state["xml"] is not None:
                    try:
                        full = bool(layer.readLayerXml(state["xml"].documentElement(), context)
                                    and layer.isValid())
                    except Exception:
                        _LOG.debug("Ignored non-fatal error", exc_info=True)
                    if not full:
                        layer = kind(source, state["name"], state["provider"])
                if not layer.isValid():
                    continue
                if full and state["places"]:
                    # The definition gave the layer its former id; its nodes
                    # of the layer tree are put back below.
                    self.project.addMapLayer(layer, False)
                    placed.extend((path, index, saved, layer)
                                  for path, index, saved in state["places"])
                else:
                    self.project.addMapLayer(layer)
                    if not full:
                        plain.append(state["name"])
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        for path, index, saved, layer in sorted(placed, key=lambda item: item[1]):
            try:
                node = QgsLayerTreeLayer.readXml(
                    saved.documentElement().firstChildElement("layer-tree-layer"),
                    self.project, context)
                parent = self._group(root, path)
                parent.insertChildNode(min(index, len(parent.children())), node)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
                if root.findLayer(layer.id()) is None:
                    root.addLayer(layer)
        try:
            manager = self.project.relationManager()
            for relation in self._relations:
                if relation.id() not in manager.relations():
                    relation.updateRelationStatus()
                    if relation.isValid():
                        manager.addRelation(relation)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._relations = []
        if plain:
            try:
                QgsMessageLog.logMessage(
                    "These layers of the previous Forest inventory results are back in the "
                    "project without their style: " + ", ".join(plain) + ".",
                    PLUGIN_NAME, _WARNING)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self.deleteLater()


class ForestInventoryAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    PLATFORM = "PLATFORM"
    BOUNDARY = "BOUNDARY"
    INSIDE_ONLY = "INSIDE_ONLY"
    AREA_HA = "AREA_HA"
    OUTPUT = "OUTPUT"
    ACCEPT_LICENCE = "ACCEPT_LICENCE"
    LOAD = "LOAD_RESULTS"
    OPEN_REPORT = "OPEN_REPORT"
    DEVICE = "DEVICE"
    UNITS = "UNITS"
    CRS = "CRS"
    DBH_FEET_RULE = "DBH_FEET_RULE"
    POINT_CLOUD = "POINT_CLOUD"
    TREES_FILE = "TREES_FILE"
    TREES_TABLE = "TREES_TABLE"
    STAND_TABLE = "STAND_TABLE"
    DTM = "DTM"
    DSM = "DSM"
    CHM = "CHM"
    REPORT = "REPORT"
    RUN_RECORD = "RUN_RECORD"
    TREES = "TREES"
    STEMS = "STEMS"
    POINTS = "POINTS"

    def __init__(self):
        super().__init__()
        self._layers = None
        self._cloud_layer_crs = QgsCoordinateReferenceSystem()
        self._post_processors = []
        self._report = ""
        self._cloud = QgsCoordinateReferenceSystem()     # CRS of the coordinates
        self._relabel = False       # the engine labels 2D results with a wrong code

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "forestinventory"

    def displayName(self) -> str:  # noqa: N802
        return "Forest inventory"

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("forest")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("forest")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Segments the trees of a forest point cloud (tripod or mobile scanner) and "
                "measures stems, heights, crowns and stand figures.")

    def shortHelpString(self) -> str:  # noqa: N802
        from ..utils.forest_engine import LICENCE_SUMMARY_HTML
        megabytes = forest_config.DOWNLOAD_BYTES / 1e6
        return (
            "<p>Finds the individual trees of a forest point cloud and writes a forest "
            "inventory: every point gets the number of its tree, and every tree its "
            "position, height, crown and, where the stem is visible, its diameter at breast "
            "height (DBH).</p>"
            "<p><b>Platform, and what each one gives.</b> Say how the point cloud was "
            "scanned; there is no default.</p>"
            "<table border='1' cellspacing='0' cellpadding='4'>"
            "<tr><th>Platform</th><th>Status</th><th>Products</th></tr>"
            "<tr><td>TLS: scanner on a tripod</td><td>ready</td><td rowspan='2'>"
            "tree number of every point; position, height, crown area, outline and volume of every "
            "tree; stem diameter at breast height (DBH) where the stem is visible; stems and "
            "basal area per hectare; terrain, surface and canopy height rasters; report</td></tr>"
            "<tr><td>MLS: mobile or handheld scanner</td><td>ready</td></tr>"
            "<tr><td>ULS: drone scanner</td><td>coming</td><td rowspan='3'>not available "
            "yet: the tool stops and says so</td></tr>"
            "<tr><td>ALS dense: airborne</td><td>coming</td></tr>"
            "<tr><td>ALS standard: airborne</td><td>coming</td></tr></table>"
            "<p><b>Points.</b> Every point of the file is written back to the result point "
            "cloud; the tool never thins it. Above "
            f"{forest_config.ENGINE_GRID_POINTS / 1e6:.0f} million points the tree model works "
            "on a working grid (one point per small cell, and every point takes the tree of "
            "its cell): the run says so, and trees can differ slightly from a run at full "
            "detail.</p>"
            "<p><b>Ground.</b> The ground class of the file (class 2) is used when the file "
            "has at least three such points. Otherwise the plugin's ground filter computes "
            "the ground, and the run says so: check the terrain raster.</p>"
            "<p><b>Units and CRS.</b> The CRS is read from the file. Metres, international "
            "feet and US survey feet are handled: the tool measures in metres and writes "
            "coordinates, rasters and the height above ground of the points in the units of "
            "the file. The tables give diameters in cm and inches and heights in metres and "
            "feet. Geographic coordinates (degrees) "
            "cannot be measured in: reproject the file first. Fill <i>CRS of the point "
            "cloud</i> only for a file that has none.</p>"
            "<p><b>Plot area.</b> Figures per hectare need an area. Give the plot boundary "
            "(one polygon) or the plot area in hectares when you know it. Without them the "
            "area is the ground covered by the data, which is an estimate and is labelled "
            "so. With a boundary, only the trees whose stem is inside its outer line enter "
            "the stand figures; holes of the polygon are ignored, with a warning. When both "
            "a boundary and an area are given, the area given is used. By itself the "
            "boundary does not cut the point cloud: the whole file "
            "is processed, and trees found outside it (or objects taken for trees, such as "
            "parts of buildings) stay in the point cloud and in the layers, outside the "
            "stand figures.</p>"
            "<p><b>Process only the points inside the plot boundary.</b> Tick it when the "
            "file holds more than the plot, for example buildings or roads around a "
            "stand. The trees and the stems are then looked for among the points inside "
            "the boundary alone, which is also faster. Every point of the file is still "
            "written back: those outside get the tree number 0. The rasters cover the "
            "whole file. Trees are cut at the boundary: a crown that reaches over it is "
            "measured on the part inside.</p>"
            "<p><b>Results.</b> Tick the results to write; they go to the output folder, "
            "named after the input file. By default all are ticked except the terrain and "
            "surface rasters. The tool computes every result in any case: the ticks choose "
            "which ones are written and loaded, so unticking saves disk space and layers, not "
            "time. The record of the run (<code>_run.json</code>) is always written, and a "
            "run with nothing ticked is refused. Files of an earlier run whose results are "
            "not ticked stay in the folder, and the run says that they do not match it. The "
            "layers loaded go into one group named after the file.</p><ul>"
            "<li><i>Point cloud with tree numbers</i>, <code>_trees.laz</code>: every input "
            "point and field, plus three fields "
            "stored with each point: <code>treeID</code> (the number of its tree, a whole "
            "number; 0 = no tree), <code>tree_score</code> (how sure the tree is, 0 to 1) "
            "and <code>hag</code> (height above ground). A field of the input with one of "
            "these names is kept and the new one gets a suffix (<code>_1</code>). The same "
            "tree number is the column <code>tree_id</code> of the tables and layers, so "
            "a tree can be followed from its points to its row. A stem measured in "
            "points that belong to no tree has a negative number there.</li>"
            "<li><i>Trees and stems</i>: the layers <i>trees</i> (points at the stems, all "
            "attributes) and <i>stem_circles</i> (the stem diameters at breast height; "
            "<code>dbh_status</code> says whether each one is measured, extrapolated or "
            "predicted) of <code>_trees.gpkg</code>, and the same trees as a table, "
            "<code>_trees.csv</code> (not loaded: the layer trees has its columns).</li>"
            "<li><i>Crowns</i>: the layer <i>crowns</i> of <code>_trees.gpkg</code> (crown "
            "outlines with their area and volume).</li>"
            "<li><i>Canopy height</i>, <code>_chm.tif</code>, and <i>terrain and surface</i>, "
            "<code>_dtm.tif</code> and <code>_dsm.tif</code>: rasters.</li>"
            "<li><i>Stand figures and report</i>: <code>_stand.csv</code> (the stand figures "
            "with diameter and height classes) and <code>_report.html</code> (a one-page "
            "report, opened at the end of the run when asked).</li>"
            "<li><code>_run.json</code>: the record of the run (inputs, units, settings, "
            "versions, timings, results written).</li></ul>"
            "<p><b>How to read the figures.</b> The stand figures (stems per hectare, basal "
            "area, mean and dominant height) are computed on one population: the "
            "<i>counted stems</i>, which have a diameter and are not doubtful. Trees "
            "for which no stem diameter can be measured or derived keep their height and "
            "crown and have an <b>empty DBH</b>. When breast height is hidden, the diameter "
            "of an accepted stem is extrapolated or predicted from the taper of the stem "
            "above it; <code>dbh_status</code> tells these apart from measured diameters. "
            "Doubtful stems (low grade, outside every tree) "
            "are listed apart, and the totals with them are given next to the main "
            "figures. The report states the population and the area behind each figure, "
            "and the column <code>flags</code> says what to review.</p>"
            "<p><b>Cancel and rerun.</b> The results of a run appear together at its end, "
            "after they were checked. A run cancelled or failed before that point puts the "
            "output folder back as it was, with the results of a previous run. If a "
            "previous result cannot be put back because a program holds its file, it is "
            "kept in a folder whose name starts with <code>.previous_</code>, and the run "
            "says so. Once the new results are in place they are kept: a Cancel or a "
            "failure after that point says so, and the files in the folder are the new ones. "
            "Before a rerun into the same "
            "folder, the layers of the previous results are taken out of the project so "
            "that their files can be replaced; they come back with their style and their "
            "place in the layer list when the run does not finish (a layer whose style "
            "cannot be read back returns without it, and the log says so). A result layer "
            "that is being edited stops the rerun before anything is removed. One run at a "
            "time writes into an output folder: a second one, in this or another QGIS "
            "window, waits.</p>"
            "<p><b>What it needs.</b> The AI environment of the classifiers (their Setup "
            "installs it) and the forest engine, downloaded at the first run "
            f"({megabytes:.0f} MB, once). The tree model needs the sparse convolution "
            "library spconv, also for a run on the processor (CPU). The Setup installs it on "
            "computers with an NVIDIA GPU; where it is missing, the tool says so at once and "
            "runs nothing. About 0.15 GB of GPU memory per million "
            "points; memory of the computer: about 0.3 GB per million points. These are "
            "estimates: wide extents and many extra fields need more.</p>"
            + LICENCE_SUMMARY_HTML
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER))
        platform = QgsProcessingParameterEnum(
            self.PLATFORM, "Platform (how the point cloud was scanned)",
            options=[label for _key, label, _handled in forest_config.PLATFORMS],
            defaultValue=0)
        # The tool panel greys out the platforms that are not ready and shows
        # what the chosen one gives.
        platform.setMetadata({"alc_options": {
            "disabled": [i for i, (key, _l, handled) in enumerate(forest_config.PLATFORMS)
                         if key and not handled],
            "details": [forest_config.PLATFORM_PRODUCTS[key]
                        for key, _l, _h in forest_config.PLATFORMS]}})
        self.addParameter(platform)
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.BOUNDARY, "Plot boundary (one polygon, optional)",
            [QgsProcessing.TypeVectorPolygon], optional=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.INSIDE_ONLY, "Process only the points inside the plot boundary",
            defaultValue=False))
        area = QgsProcessingParameterNumber(
            self.AREA_HA, "Plot area in hectares (optional; used instead of the boundary's area)",
            type=_NUMBER_DOUBLE, optional=True, minValue=0.0001, maxValue=1000000.0)
        area.setMetadata({"widget_wrapper": {"decimals": 4}})
        self.addParameter(area)
        defaults = {key: default for key, _f, _l, default in forest_config.PRODUCTS}
        for name, key, text in WRITE_PARAMETERS:
            self.addParameter(QgsProcessingParameterBoolean(name, text,
                                                            defaultValue=defaults[key]))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT, "Output folder"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.ACCEPT_LICENCE,
            "I accept the licence of the forest engine (non-commercial use; asked once)",
            defaultValue=False))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD, "Load the results in QGIS when finished", defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.OPEN_REPORT, "Open the report when finished", defaultValue=True))
        for parameter in (
                QgsProcessingParameterEnum(
                    self.DEVICE, "Device",
                    options=["Automatic (NVIDIA GPU when there is one)", "NVIDIA GPU",
                             "Processor (CPU), much slower"], defaultValue=0),
                QgsProcessingParameterEnum(
                    self.UNITS, "Units of the point cloud",
                    options=[label for _value, label in UNITS], defaultValue=0),
                QgsProcessingParameterCrs(
                    self.CRS, "CRS of the point cloud (only if it has none)", optional=True),
                QgsProcessingParameterBoolean(
                    self.DBH_FEET_RULE,
                    "Measure the diameter at 4.5 ft (1.37 m) instead of 1.3 m",
                    defaultValue=False)):
            parameter.setFlags(parameter.flags() | _FLAG_ADVANCED)
            self.addParameter(parameter)
        for name, text in ((self.POINT_CLOUD, "Point cloud with tree numbers"),
                           (self.TREES_FILE, "Trees, crowns and stem circles (GeoPackage)"),
                           (self.TREES_TABLE, "Trees (CSV)"),
                           (self.STAND_TABLE, "Stand figures (CSV)"),
                           (self.DTM, "Terrain raster (DTM)"), (self.DSM, "Surface raster (DSM)"),
                           (self.CHM, "Canopy height raster (CHM)"),
                           (self.RUN_RECORD, "Record of the run (JSON)")):
            self.addOutput(QgsProcessingOutputFile(name, text))
        self.addOutput(QgsProcessingOutputHtml(self.REPORT, "Report"))
        self.addOutput(QgsProcessingOutputNumber(self.POINTS, "Points in the file"))
        self.addOutput(QgsProcessingOutputNumber(self.TREES, "Trees"))
        self.addOutput(QgsProcessingOutputNumber(self.STEMS, "Counted stems"))

    # ------------------------------------------------------------------
    def _platform(self, parameters, context):
        index = self.parameterAsEnum(parameters, self.PLATFORM, context)
        if not 0 <= index < len(forest_config.PLATFORMS):
            index = 0
        return forest_config.PLATFORMS[index]

    def _products(self, parameters, context) -> list:
        """The product keys ticked, in the order of the panel."""
        return [key for name, key, _text in WRITE_PARAMETERS
                if self.parameterAsBoolean(parameters, name, context)]

    def checkParameterValues(self, parameters, context):  # noqa: N802
        ok, message = super().checkParameterValues(parameters, context)
        if not ok:
            return ok, message
        if not self._products(parameters, context):
            return False, NOTHING_TICKED
        key, label, handled = self._platform(parameters, context)
        if not key:
            return False, PLATFORM_MISSING
        if not handled:
            return False, NOT_READY.format(label=label.split(" (")[0])
        if (self.parameterAsBoolean(parameters, self.INSIDE_ONLY, context)
                and parameters.get(self.BOUNDARY) in (None, "")):
            return False, INSIDE_NEEDS_BOUNDARY
        from ..utils import forest_engine
        if not (forest_engine.licence_accepted()
                or self.parameterAsBoolean(parameters, self.ACCEPT_LICENCE, context)):
            return False, LICENCE_MISSING
        return True, ""

    def _planned(self, parameters, context):
        """(output folder, name, {key: path}) of the run, or None."""
        text = (self.parameterAsFile(parameters, self.INPUT, context)
                or self.parameterAsString(parameters, self.INPUT, context) or "").split("|")[0]
        folder = full_path(self.parameterAsString(parameters, self.OUTPUT, context))
        if not text or not folder:
            return None
        name = file_stem(text)
        if ".qgis-view" in name:
            name = name.split(".")[0]
        folder = Path(folder)
        return folder, name, {key: folder / value for key, value in product_names(name).items()}

    def prepareAlgorithm(self, parameters, context, feedback):  # noqa: N802
        """In the thread of the QGIS window, before the run: the CRS of the
        layer that shows the input, and what will take the layers of a
        previous run out of the project when the run starts."""
        project = context.project()
        if project is None:
            return True
        try:
            text = (self.parameterAsFile(parameters, self.INPUT, context) or "").split("|")[0]
            wanted = os.path.normcase(os.path.abspath(text)) if text else ""
            for layer in project.mapLayers().values():
                source = (layer.source() or "").split("|")[0]
                if source and wanted and os.path.normcase(os.path.abspath(source)) == wanted:
                    if layer.crs().isValid():
                        self._cloud_layer_crs = QgsCoordinateReferenceSystem(layer.crs())
                    break
            self._layers = _Layers(project)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        return True

    def _release_layers(self, feedback, output_folder, name, files) -> None:
        """Take the layers of the previous results out of the project: their
        files could not be replaced otherwise."""
        if self._layers is None:
            return
        paths = list(files.values())
        if "laz" in files:
            # The copies QGIS made to display the previous point cloud.
            paths.append(output_folder / f"{name}_trees.copc.laz")
            paths.extend(output_folder.glob(f"{name}_trees.*.qgis-view.copc.laz"))
        count = self._layers.release(paths)
        if count:
            # The window deletes the removed layers at its next turn.
            limit = time.monotonic() + RELEASE_WAIT_S
            while time.monotonic() < limit and not all(replaceable(path) for path in paths):
                if feedback.isCanceled():
                    break
                time.sleep(0.1)
            feedback.pushInfo(
                f"{count} layer(s) of the previous results in {output_folder} were taken out "
                "of the project so that their files can be replaced. They come back with the "
                "new results, or as they were if the run does not finish.")

    # ------------------------------------------------------------------
    def _boundary(self, parameters, context, feedback, cloud_crs):
        """The exterior ring [[x, y], ...] of the plot boundary in the
        coordinates of the point cloud, or None when none is given."""
        source = self.parameterAsSource(parameters, self.BOUNDARY, context)
        if source is None:
            return None
        polygon_crs = source.sourceCrs()
        transform = None
        if cloud_crs.isValid() and polygon_crs.isValid() and polygon_crs != cloud_crs:
            transform = QgsCoordinateTransform(polygon_crs, cloud_crs, context.transformContext())
            feedback.pushInfo(
                f"The plot boundary is in {polygon_crs.authid() or polygon_crs.description()} "
                f"and the point cloud in {cloud_crs.authid() or cloud_crs.description()}: the "
                "boundary is reprojected to the point cloud.")
        elif cloud_crs.isValid() != polygon_crs.isValid():
            feedback.pushWarning(
                "The plot boundary and the point cloud do not both have a CRS: the "
                "coordinates of the boundary are used as they are. The stand figures are "
                "only right if both are in the same system.")
        parts = []
        for feature in source.getFeatures():
            geometry = feature.geometry()
            if geometry is None or geometry.isNull() or geometry.isEmpty():
                continue
            geometry.convertToStraightSegment()
            if transform is not None:
                try:
                    geometry.transform(transform)
                except Exception as exc:
                    raise QgsProcessingException(
                        "The plot boundary could not be reprojected to the CRS of the point "
                        f"cloud ({exc}). Check the CRS of the boundary layer.") from exc
            parts.append(geometry)
        if not parts:
            raise QgsProcessingException(
                "The plot boundary layer (or its selection) holds no polygon. Empty the "
                "parameter to use the area covered by the data.")
        merged = QgsGeometry.unaryUnion(parts) if len(parts) > 1 else parts[0]
        polygons = merged.asMultiPolygon() if merged.isMultipart() else [merged.asPolygon()]
        polygons = [polygon for polygon in polygons if polygon and len(polygon[0]) >= 4]
        if len(polygons) != 1:
            raise QgsProcessingException(
                f"The plot boundary is made of {len(polygons)} separate polygons; the stand "
                "figures need one plot. Select one polygon (tick 'Selected features only'), "
                "or run the tool once per plot.")
        rings = polygons[0]
        if len(rings) > 1:
            feedback.pushWarning(
                f"The plot boundary has {len(rings) - 1} hole(s). They are ignored: the area "
                "and the trees of the stand figures are those inside the outer line.")
        return [[float(point.x()), float(point.y())] for point in rings[0]]

    def _area(self, parameters, context):
        """The plot area given by hand (ha), or None."""
        value = parameters.get(self.AREA_HA)
        try:
            if value is None or str(value).strip() in ("", "NULL", "None"):
                return None
            if hasattr(value, "isNull") and value.isNull():
                return None
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        area = float(self.parameterAsDouble(parameters, self.AREA_HA, context))
        return area if area > 0 else None

    def _say_code_problem(self, feedback, code, crs) -> None:
        """Warn when the engine cannot label its rasters and its GeoPackage
        with the CRS of the coordinates; the layers loaded here then get it."""
        problem = engine_code_problem(code, crs)
        if not problem:
            return
        self._relabel = True
        right = horizontal_part(crs)
        named = right.authid() or right.description() or "the CRS of the point cloud"
        if problem == "missing":
            start = ("The CRS of this point cloud is written without an EPSG code. The forest "
                     f"engine {forest_config.ENGINE_VERSION} then writes the rasters and the "
                     "GeoPackage of the result without a CRS.")
        else:
            start = ("The CRS of this point cloud has several parts and no EPSG code of its "
                     f"own. The forest engine {forest_config.ENGINE_VERSION} then labels the "
                     f"rasters and the GeoPackage of the result EPSG:{code}, which is not the "
                     "CRS of the coordinates.")
        feedback.pushWarning(
            f"{start} The layers loaded here are given the CRS of the point cloud ({named}). "
            "When you open these files yourself or in another program, assign them that CRS.")

    def _cloud_crs(self, parameters, context, feedback, probe, source_path):
        """(CRS of the coordinates, EPSG and WKT to give the engine)."""
        info = probe["file"]
        declared = self.parameterAsCrs(parameters, self.CRS, context)
        declared_valid = declared is not None and declared.isValid()
        in_file = bool(info.get("wkt") or info.get("epsg"))
        error = probe.get("crs_error") or ""
        if in_file:
            file_crs = las_header_crs(info)
            if declared_valid and file_crs.isValid() and declared != file_crs:
                raise QgsProcessingException(
                    f"The point cloud is in {file_crs.authid() or file_crs.description()} "
                    "(from its file header), but the CRS parameter says "
                    f"{declared.authid() or declared.description()}. Leave the CRS parameter "
                    "empty: it is only for a point cloud that has no CRS. If the file's CRS "
                    "is wrong, write the right one into the file first (Processing > Point "
                    "cloud data management > Assign projection).")
            # QGIS's reading of the CRS decides; the engine's own guess (by
            # the range of the code, without a CRS database) only when QGIS
            # cannot read it.
            if (file_crs.isGeographic() if file_crs.isValid() else "geographic" in error):
                raise QgsProcessingException(
                    f"'{source_path.name}' is in geographic coordinates (degrees). Stems and "
                    "heights cannot be measured in degrees: reproject the file to a projected "
                    "CRS in metres or feet (Processing > Point cloud data management > "
                    "Reproject), then run the tool again. Nothing was run.")
            feedback.pushInfo(
                f"Point cloud CRS: {file_crs.authid() or file_crs.description() or 'in the file'} "
                "(from the file header).")
            self._say_code_problem(feedback, (probe.get("crs") or {}).get("epsg"), file_crs)
            if "cannot tell the units" in error and file_crs.isValid():
                # The file names its CRS by a code alone: QGIS knows its units.
                feedback.pushInfo("The file names its CRS by its code only: the units are "
                                  "read from the CRS database of QGIS.")
                return file_crs, None, wkt1(file_crs)
            return file_crs, None, ""
        chosen, origin = QgsCoordinateReferenceSystem(), ""
        if self._cloud_layer_crs.isValid():
            chosen, origin = self._cloud_layer_crs, "its layer in the project"
        if declared_valid:
            if chosen.isValid() and declared != chosen:
                raise QgsProcessingException(
                    f"The layer of the point cloud is in {chosen.authid() or chosen.description()}"
                    f", but the CRS parameter says {declared.authid() or declared.description()}"
                    ". Empty the CRS parameter, or set the CRS of the layer to the right one.")
            chosen, origin = declared, "the CRS parameter"
        if not chosen.isValid():
            return chosen, None, ""
        if chosen.isGeographic():
            raise QgsProcessingException(
                f"The CRS given for the point cloud ({chosen.authid() or chosen.description()}"
                ") is geographic (degrees). Stems and heights cannot be measured in degrees: "
                "give the projected CRS the coordinates are in. Nothing was run.")
        feedback.pushInfo(f"The file has no CRS: using {chosen.authid() or chosen.description()} "
                          f"(from {origin}). It is written into the results.")
        self._say_code_problem(feedback, epsg_of(chosen), chosen)
        return chosen, epsg_of(chosen), wkt1(chosen)

    # ------------------------------------------------------------------
    def _worker(self, python, mode, job, work, feedback, on_message=None, cancelled=None):
        """Run the worker; returns (exit code, {"result", "error", "cancelled"}).
        Raises ToolCancelled when it was ended from outside."""
        from ..utils import forest_engine
        from ..utils.tool_process import run_tool, tool_environment

        job_path = Path(work) / f"{mode}.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        state = {"result": None, "error": "", "cancelled": False}

        def on_line(line):
            line = line.strip()
            if not line:
                return
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            if not isinstance(message, dict):
                feedback.pushConsoleInfo(line)
                return
            if "result" in message:
                state["result"] = message["result"]
            elif "error" in message:
                state["error"] = str(message["error"])
            elif "cancelled" in message:
                state["cancelled"] = True
            elif on_message is not None:
                on_message(message)

        env = tool_environment()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        forest_engine.drop_bytecode()
        try:
            code = run_tool([python, "-B", str(WORKER), mode, str(job_path)], on_line,
                            cancelled or feedback.isCanceled, env=env, cwd=str(work),
                            warn=feedback.pushWarning)
        except FileNotFoundError as exc:
            raise QgsProcessingException(
                f"The AI environment of the plugin could not be started ({exc}). Run the "
                f"Setup again: Plugins > {PLUGIN_NAME} > Repair dependencies.") from exc
        return code, state

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        try:
            with contextlib.ExitStack() as held:
                results = self._process(parameters, context, feedback, held)
        except BaseException:
            # The previous results are still there: their layers come back.
            layers, self._layers = self._layers, None
            if layers is not None:
                layers.restore()
            raise
        layers, self._layers = self._layers, None
        if layers is not None:
            if self.parameterAsBoolean(parameters, self.LOAD, context):
                layers.forget()
            else:
                # Not asked to load the new results: the layers that were
                # there come back, and show the new files.
                layers.restore()
        return results

    def _process(self, parameters, context, feedback, held):
        from ..core.run_lock import exclusive_run
        from ..utils import forest_engine
        from ..utils.tool_process import ToolCancelled
        from ..utils.window_lock import LockWaitCancelled, lock_name
        from ..utils.venv_manager import get_venv_python_path, get_venv_status

        products = self._products(parameters, context)
        if not products:
            raise QgsProcessingException(NOTHING_TICKED)
        key, label, handled = self._platform(parameters, context)
        if not key:
            raise QgsProcessingException(PLATFORM_MISSING)
        if not handled:
            raise QgsProcessingException(NOT_READY.format(label=label.split(" (")[0]))
        source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
        name = file_stem(source_path)
        # The files this run writes: those of the ticked products and the record.
        delivered = forest_config.product_files(products)
        files = {k: output_folder / v for k, v in product_names(name).items() if k in delivered}
        if source_path.parent.resolve() == output_folder.resolve() and \
                source_path.name.lower() == product_names(name)["laz"].lower():
            raise QgsProcessingException(
                "The output point cloud would replace the input file. Choose another "
                "output folder.")

        # ---- licence, environment, engine --------------------------------
        refuse_without_nvidia("Forest inventory", "The tree model")
        if not forest_engine.licence_accepted():
            if not self.parameterAsBoolean(parameters, self.ACCEPT_LICENCE, context):
                raise QgsProcessingException(LICENCE_MISSING)
            forest_engine.accept_licence()
            feedback.pushInfo("Licence of the forest engine accepted (recorded on this "
                              "computer; it is not asked again).")
        ready, status = get_venv_status()
        if not ready:
            from ..dialogs.deps_install_dialog import setup_button_label
            raise QgsProcessingException(
                "The Forest inventory tool runs in the AI environment of the classifiers, "
                f"which is not ready on this computer ({status}).\n\nOpen the Setup panel "
                f"with Plugins > {PLUGIN_NAME} > Repair dependencies (opening a classifier "
                f"from the toolbar opens it too) and click {setup_button_label()}. The setup "
                "installs everything in the plugin's own folder, without administrator "
                "rights. Then run this tool again. Nothing was run.")
        python = get_venv_python_path()
        try:
            installation = forest_engine.ensure(feedback.pushInfo, feedback.isCanceled)
        except forest_engine.ForestEngineUnavailable as exc:
            raise QgsProcessingException(str(exc)) from exc
        if feedback.isCanceled():
            raise QgsProcessingException("Cancelled: nothing was run.")

        # One run writes into an output folder at a time, in this QGIS and
        # in any other window: a run puts the folder back after a Cancel from
        # what it finds there, which must not be the files of another run.
        # Taken before the layers are released and the folder is listed.
        try:
            held.enter_context(forest_engine.between_windows(
                lock_name("output", output_folder), feedback.isCanceled, feedback.pushInfo,
                "Another Forest inventory run is writing into this output folder (in this "
                "or another QGIS window): waiting for it to finish.",
                feedback.pushWarning))
        except LockWaitCancelled:
            raise QgsProcessingException("Cancelled: nothing was run.") from None

        self._refuse_other_files(output_folder, files)
        self._release_layers(feedback, output_folder, name, files)
        locked = [path.name for path in files.values() if not replaceable(path)]
        if locked:
            raise QgsProcessingException(
                "These results of a previous run are open in a program and cannot be "
                f"replaced: {', '.join(locked)}. Close them (in QGIS, a spreadsheet or a "
                "viewer), or choose another output folder, then run again. Nothing was run.")

        existed = output_folder.is_dir()
        before = folder_listing(output_folder)
        work = Path(tempfile.mkdtemp(prefix="alc_forest_"))
        try:
            return self._run(parameters, context, feedback, python, installation, source_path,
                             output_folder, name, files, key, label, work, exclusive_run,
                             ToolCancelled, before, existed)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    @staticmethod
    def _refuse_other_files(output_folder, files) -> None:
        """Files with the names of this tool's results that it did not make (Tree segmentation
        and Building footprints use some of the same names) are never replaced. The record of a
        run lists its files and those of earlier runs it left there (since 1.8.1; the names in an
        older record are taken to be ours, as before)."""
        try:
            record = json.loads(files["run"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        own = set()
        if isinstance(record, dict) and {"stand", "stems", "segmentation"} & set(record):
            listed, kept = record.get("files"), record.get("files_kept")
            own = ({Path(str(path)).name for path in listed.values()} | set(map(str, kept))
                   | {files["run"].name} if isinstance(listed, dict) and isinstance(kept, list) else
                   {path.name for path in files.values()})
        there = [path.name for path in files.values() if path.name not in own and path.exists()]
        if there:
            raise QgsProcessingException(
                "The output folder holds files with the names of this tool's results that it did "
                f"not make: {', '.join(there)}. Choose another output folder, so that they are not "
                "replaced. Nothing was run.")

    def _leave_folder_as_it_was(self, output_folder, name, before, existed, feedback):
        """After a run that wrote no result: the output folder as before it.
        Returns True when it is."""
        different = restore_folder(output_folder, name, before)
        if not existed and not folder_listing(output_folder):
            try:
                os.rmdir(output_folder)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        if different:
            kept = [entry for entry in different if entry.startswith(".previous_")]
            feedback.pushWarning(
                f"The output folder {output_folder} could not be put back exactly as it was "
                f"before the run. Check: {', '.join(different)}."
                + (" Do not delete " + ", ".join(kept) + ": it holds results of the previous "
                   "run that could not be put back, probably because a program has their "
                   "files open. Close that program, then move its files back into the output "
                   "folder." if kept else ""))
        return not different

    @staticmethod
    def _clear_leftovers(output_folder, before):
        """After the new results were put in place by a worker that could not
        finish: its staging folder and the previous results it had moved
        aside, which it would have deleted itself, go. Only the folders this
        run made (not in ``before``)."""
        for entry in sorted(folder_listing(output_folder) - set(before)):
            path = Path(output_folder) / entry
            if entry.startswith((".staging_", ".previous_")) and path.is_dir():
                shutil.rmtree(path, ignore_errors=True)

    def _run(self, parameters, context, feedback, python, installation, source_path,
             output_folder, name, files, platform, platform_label, work, exclusive_run,
             ToolCancelled, before, existed):
        base_job = {"input": str(source_path), "engine": str(installation.engine),
                    "weights": str(installation.weights)}

        # ---- the file and the computer ------------------------------------
        feedback.pushInfo(f"Reading the header of {source_path.name}...")
        try:
            code, state = self._worker(python, "probe", base_job, work, feedback)
        except ToolCancelled:
            raise QgsProcessingException("Cancelled: nothing was run.") from None
        probe = state["result"]
        if code != 0 or not isinstance(probe, dict):
            reason = state["error"] or f"the worker stopped with code {code}"
            raise QgsProcessingException(
                f"'{source_path.name}' could not be read: {reason}\nNothing was run.")
        points = int(probe["file"]["points"])
        if points <= 0:
            raise QgsProcessingException(f"'{source_path.name}' holds no point. Nothing was run.")
        # The probe looked at the environment: what cannot run the tree model
        # is said now, not after the file was read and the ground computed.
        device = DEVICES[self.parameterAsEnum(parameters, self.DEVICE, context)]
        if "torch" in probe and not probe.get("torch"):
            raise QgsProcessingException(
                "The AI environment of the plugin could not load PyTorch"
                + (f" ({probe['torch_error']})" if probe.get("torch_error") else "")
                + f". Run Plugins > {PLUGIN_NAME} > Repair dependencies, then run this tool "
                "again. Nothing was run.")
        if "spconv" in probe and not probe.get("spconv"):
            raise QgsProcessingException(
                "The plugin's AI environment has no sparse convolution library (spconv), "
                "which the tree model needs, also for a run on the processor. The Setup of "
                "the plugin installs it on computers with an NVIDIA GPU. With such a GPU, run "
                f"Plugins > {PLUGIN_NAME} > Repair dependencies, then run this tool again; "
                "without one, the Forest inventory tool cannot run on this computer. Nothing "
                "was run.")
        if device == "cuda" and "cuda" in probe and not probe.get("cuda"):
            raise QgsProcessingException(
                "The NVIDIA GPU was asked for, but the plugin's AI environment cannot use one "
                "on this computer. Choose 'Automatic' or 'Processor (CPU)' as the device. "
                "Nothing was run.")
        cloud_crs, epsg, wkt = self._cloud_crs(parameters, context, feedback, probe, source_path)
        self._cloud = QgsCoordinateReferenceSystem(cloud_crs)
        units_value, units_label = UNITS[self.parameterAsEnum(parameters, self.UNITS, context)]
        boundary = self._boundary(parameters, context, feedback, cloud_crs)
        area = self._area(parameters, context)
        if area is not None:
            if boundary is not None:
                feedback.pushWarning(
                    "Both a plot boundary and a plot area are given: the area given by hand "
                    f"({area:g} ha) is used for the figures per hectare, and the boundary "
                    "says which trees are in the plot.")
        inside_only = self.parameterAsBoolean(parameters, self.INSIDE_ONLY, context)
        if inside_only and boundary is None:
            raise QgsProcessingException(INSIDE_NEEDS_BOUNDARY)
        if boundary is None and area is None:
            feedback.pushWarning(
                "No plot boundary or area is given: figures per hectare use the area covered "
                "by the data, which is an estimate. Give the plot boundary or its area for "
                "figures that can be compared with a field inventory.")
        if platform in forest_config.EXPERIMENTAL_DBH:
            feedback.pushWarning(
                "Drone (ULS) data: the stem diameters are experimental. They are good on "
                "dense drone data and unreliable on sparse data; a stem that cannot be "
                "measured keeps an empty diameter.")
        self._preflight(feedback, probe, points, source_path, output_folder)

        from ..utils import las_units
        job = dict(
            base_job, output_folder=str(output_folder), name=name, platform=platform,
            device=device,
            epsg=epsg, wkt=wkt, units=units_value, units_label=units_label,
            area_ha=area, boundary=boundary, inside_only=bool(inside_only),
            products=self._products(parameters, context),
            dbh_height=(forest_config.DBH_HEIGHT_FT_RULE_M
                        if self.parameterAsBoolean(parameters, self.DBH_FEET_RULE, context)
                        else forest_config.DBH_HEIGHT_M),
            cancel_file=str(work / "cancel"),
            published_file=str(work / "published"),
            # The units of EPSG codes named in the file, read in QGIS (the
            # worker has no CRS database): metres per unit, axis down.
            epsg_units={str(code): list(las_units.epsg_units(int(code)))
                        for code in probe.get("epsg_codes") or []},
            software=f"{PLUGIN_NAME} {PLUGIN_VERSION}, forest engine "
                     f"{forest_config.ENGINE_VERSION}")
        feedback.pushInfo(f"Platform: {platform_label}.")
        written = sorted(path.name for path in files.values())
        feedback.pushInfo("Results written: " + ", ".join(written) + ".")

        # ---- the run -------------------------------------------------------
        run = {"phase": "start", "asked": None, "warnings": 0}

        def ask_to_stop():
            if run["asked"] is None:
                run["asked"] = time.monotonic()
                try:
                    Path(job["cancel_file"]).write_text("cancel", encoding="utf-8")
                except OSError:
                    _LOG.debug("Ignored non-fatal error", exc_info=True)

        def on_message(message):
            if "progress" in message:
                feedback.setProgress(100.0 * float(message["progress"]))
                stage = str(message.get("stage") or "")
                if stage and stage != run.get("stage"):
                    run["stage"] = stage
                    feedback.setProgressText(stage[:1].upper() + stage[1:])
            elif "phase" in message:
                run["phase"] = str(message["phase"])
            elif "warning" in message:
                run["warnings"] += 1
                feedback.pushWarning(str(message["warning"]))
            elif "info" in message:
                feedback.pushInfo(str(message["info"]))
            if feedback.isCanceled():
                ask_to_stop()

        def cancelled():
            """True when the worker must be ended from outside now."""
            if not feedback.isCanceled():
                return False
            ask_to_stop()
            if run["phase"] not in ("products", "written"):
                # Nothing is written before the products: ending it is safe.
                return True
            return time.monotonic() - run["asked"] > PRODUCTS_GRACE_S

        def written():
            """The new results are in place. The worker says so in a message
            and, before that, in a file of the work folder written once every
            new file is in place: the file still tells when the message was
            lost (a failed channel, a process ended just after)."""
            if run["phase"] == "written":
                return True
            try:
                return Path(job["published_file"]).is_file()
            except OSError:
                return False

        def written_note(reason):
            """The run stopped after the engine had put its results in place."""
            self._clear_leftovers(output_folder, before)
            return (f"{reason}\nThe results of this run were already written when it stopped: "
                    f"the files in {output_folder} are the new ones, and their last check did "
                    "not finish. Run the tool again to be sure of them. The input file is "
                    "unchanged.")

        def recover():
            return self._leave_folder_as_it_was(output_folder, name, before, existed, feedback)

        cancelled_text = ("Cancelled: no result was written; the output folder is as it was "
                          "before the run.")
        not_restored = ("Cancelled: the results of the previous run could not all be put "
                        "back. Read the warning above.")
        try:
            with exclusive_run(feedback.isCanceled, feedback.pushInfo):
                try:
                    code, state = self._worker(python, "run", job, work, feedback,
                                               on_message, cancelled)
                except ToolCancelled:
                    if written():
                        raise QgsProcessingException(
                            written_note("Cancelled while the written results were being "
                                         "checked.")) from None
                    raise QgsProcessingException(
                        cancelled_text if recover() else not_restored) from None
        except InterruptedError:
            raise QgsProcessingException("Cancelled: nothing was run.") from None
        except QgsProcessingException:
            raise
        except Exception as exc:
            # An error of the messages or of the process itself: the worker
            # was ended. Its results are kept when they were in place;
            # otherwise what it had staged is cleared like after a Cancel.
            reason = f"The run stopped on an error ({type(exc).__name__}: {exc})."
            if written():
                raise QgsProcessingException(written_note(reason)) from exc
            if recover():
                raise QgsProcessingException(
                    f"{reason}\nNo result was written; the output folder is as it was before "
                    "the run and the input file is unchanged.") from exc
            raise QgsProcessingException(
                f"{reason}\nThe results of the previous run could not all be put back. Read "
                "the warning above. The input file is unchanged.") from exc
        except BaseException:
            if not written():
                recover()
            raise
        result = state["result"]
        if state["cancelled"] or (feedback.isCanceled() and not isinstance(result, dict)):
            if written():
                raise QgsProcessingException(
                    written_note("Cancelled while the written results were being checked."))
            raise QgsProcessingException(cancelled_text if recover() else not_restored)
        if code != 0 or not isinstance(result, dict):
            reason = state["error"] or f"the worker stopped with code {code}"
            if written():
                raise QgsProcessingException(written_note(reason))
            if recover():
                raise QgsProcessingException(
                    f"{reason}\nNo result was written; the output folder is as it was before "
                    "the run and the input file is unchanged.")
            raise QgsProcessingException(
                f"{reason}\nThe results of the previous run could not all be put back. Read "
                "the warning above. The input file is unchanged.")
        if feedback.isCanceled():
            feedback.pushInfo("Cancel arrived after the results were complete: they are kept.")
        return self._finish(parameters, context, feedback, result, files, name, probe)

    def _preflight(self, feedback, probe, points, source_path, output_folder):
        """Warnings about memory and disk, before minutes of work."""
        millions = points / 1e6
        need = millions * forest_config.HOST_GIB_PER_MILLION_POINTS
        free = probe.get("memory_free_gib")
        if free is not None and need > float(free):
            feedback.pushWarning(
                f"The run needs about {need:.0f} GB of memory for {millions:.0f} million "
                f"points; the computer has {float(free):.0f} GB available. It may stop for "
                "lack of memory: close other programs, or process a smaller part of the "
                "point cloud.")
        try:
            size = source_path.stat().st_size
            place = output_folder
            while not place.exists() and place.parent != place:
                place = place.parent
            room = shutil.disk_usage(place).free
        except OSError:
            return
        wanted = size * forest_config.DISK_FACTOR
        if room < wanted:
            feedback.pushWarning(
                f"The disk of the output folder has {room / 1e9:.1f} GB free; the results "
                f"take about the size of the input ({wanted / 1e9:.1f} GB). The run may stop "
                "when it writes them: free some space or choose another output folder.")

    # ------------------------------------------------------------------
    def _finish(self, parameters, context, feedback, result, files, name, probe):
        summary = result.get("summary") or {}
        points = int(result.get("points") or 0)
        trees = int(result.get("trees") or 0)
        stems = int(summary.get("stems") or 0)
        processed = int(result.get("points_processed") or points)
        if processed != points:
            feedback.pushInfo(
                f"{processed:,} of the {points:,} points are inside the plot boundary and were "
                "processed; the others are written back with the tree number 0.")
        feedback.pushInfo(
            f"{points:,} points in, {int(result.get('points_written') or 0):,} points out. "
            f"{trees} tree(s) segmented; {stems} counted stem(s) with a diameter; "
            f"{int(summary.get('trees_without_dbh') or 0)} tree(s) without a visible stem "
            f"(empty DBH); {int(summary.get('doubtful_stems') or 0)} doubtful stem(s), listed "
            f"apart. {result.get('seconds')} s.")
        area = summary.get("area_ha")
        if area is not None:
            feedback.pushInfo(
                f"Stand figures on the counted stems, area {float(area):g} ha "
                f"({summary.get('area_source')}): {summary.get('stems_per_ha')} stems/ha, basal "
                f"area {summary.get('basal_area_m2_per_ha')} m2/ha, mean DBH "
                f"{summary.get('mean_dbh_cm')} cm, mean height {summary.get('mean_height_m')} m, "
                f"dominant height {summary.get('dominant_height_m')} m.")
        if trees == 0:
            feedback.pushWarning(
                "No tree was found. Check the platform, the ground classification and the "
                "units of the point cloud.")
        fields = result.get("laz_fields") or {}
        renamed = [f"{base} is written as {used}" for base, used in fields.items() if base != used]
        if renamed:
            feedback.pushWarning(
                "The input already has field(s) with the names of the results; they are "
                "kept, and the new ones get a suffix: " + "; ".join(renamed) + ".")
        cloud_layer_crs = None
        if result.get("crs_record_lost"):
            # A CRS record of the file did not reach the result point cloud.
            cloud_layer_crs = self._cloud
        folder = files["run"].parent
        feedback.pushInfo(f"Results in {folder}")
        # Files of products not ticked, left by an earlier run of this name:
        # they are not replaced, and they do not match this run.
        earlier = sorted(file_name for key, file_name in product_names(name).items()
                         if key not in files and (folder / file_name).is_file())
        if earlier:
            feedback.pushWarning(
                f"These files in the output folder come from an earlier run and were not "
                f"replaced, since their results are not ticked: {', '.join(earlier)}. They do "
                "not match this run: remove them, or tick their results and run again.")
        stale = folder / f"{name}_trees.copc.laz"
        if "laz" in files and stale.is_file():
            # The display index QGIS made for the previous point cloud.
            try:
                stale.unlink()
            except OSError:
                feedback.pushWarning(
                    f"{stale.name} (the display copy QGIS made of a previous result) could "
                    "not be removed: delete it before opening the new point cloud, or QGIS "
                    "shows the previous one.")
        if self.parameterAsBoolean(parameters, self.LOAD, context):
            self._load(context, feedback, files, name, probe, fields, cloud_layer_crs)
        self._report = (str(files["report"])
                        if "report" in files
                        and self.parameterAsBoolean(parameters, self.OPEN_REPORT, context) else "")
        # The outputs of the results not ticked are not returned (a model
        # that reads one of them gets no value).
        outputs = {self.OUTPUT: str(folder), self.POINTS: points, self.TREES: trees,
                   self.STEMS: stems}
        for key, output in (("laz", self.POINT_CLOUD), ("gpkg", self.TREES_FILE),
                            ("csv", self.TREES_TABLE), ("stand", self.STAND_TABLE),
                            ("dtm", self.DTM), ("dsm", self.DSM), ("chm", self.CHM),
                            ("report", self.REPORT), ("run", self.RUN_RECORD)):
            if key in files:
                outputs[output] = str(files[key])
        return outputs

    def _load(self, context, feedback, files, name, probe, fields, cloud_layer_crs=None):
        project = context.project()
        if project is None:
            feedback.pushInfo("No project in this context: the results are not loaded as layers.")
            return
        group = f"{name}: forest inventory"
        layers = set()
        if "gpkg" in files:
            layers = set(_layer_names(files["gpkg"]))
        # From the bottom of the group to its top. The tables are not loaded:
        # the layer trees has the columns of the trees table, and the stand
        # figures are in the report.
        entries = []
        if "dtm" in files:
            entries += [(str(files["dtm"]), f"{name}: terrain (DTM)", self.DTM, 1),
                        (str(files["dsm"]), f"{name}: surface (DSM)", self.DSM, 2)]
        if "chm" in files:
            entries.append((str(files["chm"]), f"{name}: canopy height (CHM)", self.CHM, 3))
        for layer, title, order in (("crowns", "crowns", 5), ("stem_circles", "stem circles", 6),
                                    ("trees", "trees", 7)):
            if layer in layers:
                entries.append((f"{files['gpkg']}|layername={layer}", f"{name}: {title}",
                                self.TREES_FILE, order))
        for source, title, output, order in entries:
            details = QgsProcessingContext.LayerDetails(title, project, output)
            force_layer_name(details)
            place_in_group(details, group, order)
            if self._relabel:
                # Rasters and GeoPackage layers: the CRS of the coordinates.
                post = _SetCrs(horizontal_part(self._cloud))
                self._post_processors.append(post)
                details.setPostProcessor(post)
            context.addLayerToLoadOnCompletion(source, details)
        if "laz" not in files:
            return
        info = dict(probe["file"])
        info["extra_dimensions"] = list(info.get("extra_dimensions") or []) + list(fields.values())
        register_point_cloud_output(self, files["laz"], self.POINT_CLOUD, context, feedback,
                                    info, layer_name=f"{name}: trees (point cloud)",
                                    group=group, order=0)
        if cloud_layer_crs is not None and cloud_layer_crs.isValid():
            post = _SetCrs(cloud_layer_crs, getattr(self, "_post_processor", None))
            self._post_processors.append(post)
            for source, details in context.layersToLoadOnCompletion().items():
                if details.outputName == self.POINT_CLOUD:
                    context.layerToLoadOnCompletionDetails(source).setPostProcessor(post)

    def postProcessAlgorithm(self, context, feedback):  # noqa: N802
        """In the thread of the QGIS window, after a successful run."""
        report, self._report = self._report, ""
        if report and os.path.isfile(report):
            try:
                from qgis.utils import iface
            except ImportError:
                iface = None
            if iface is not None:
                QDesktopServices.openUrl(QUrl.fromLocalFile(report))
        return {}
