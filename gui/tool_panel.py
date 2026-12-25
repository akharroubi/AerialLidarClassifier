"""Dock panel of a tool, built from the parameters of its Processing algorithm.

One class serves every tool of the toolbar (building footprints, class
from polygons). The form is made of QGIS's own Processing widgets for the
algorithm's parameters, and Run starts that same algorithm as a background
task. The panel and the Processing Toolbox therefore offer the same
options and run the same code; a parameter added to an algorithm appears
in its panel without a line changed here.

What the panel adds to the Toolbox dialog: it stays docked next to the
map, proposes an output next to the input file, and reports warnings where
they cannot be missed (status line, log opened, QGIS message bar).
"""
import html
import logging
import os
import time
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsProcessingAlgRunnerTask,
    QgsProcessingContext,
    QgsProcessingFeedback,
    QgsProcessingOutputLayerDefinition,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProject,
    QgsSettings,
)
from qgis.gui import (
    QgsCollapsibleGroupBox,
    QgsGui,
    QgsProcessingContextGenerator,
    QgsProcessingGui,
    QgsProcessingParameterWidgetContext,
)
from qgis.PyQt.QtCore import Qt, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices, QPalette
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QDockWidget,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QCheckBox,
    QComboBox,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..config import SETTINGS_PREFIX
from ..utils.compat import scoped_enum
from ..utils.result_layers import load_results
from .point_cloud_input import PointCloudInput, layer_file

_LOG = logging.getLogger(__name__)

try:
    _FLAG_ADVANCED = Qgis.ProcessingParameterFlag.Advanced
    _FLAG_HIDDEN = Qgis.ProcessingParameterFlag.Hidden
    _POINT_CLOUD = Qgis.ProcessingSourceType.PointCloud
except AttributeError:
    from qgis.core import QgsProcessing
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _FLAG_HIDDEN = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagHidden")
    _POINT_CLOUD = QgsProcessing.TypePointCloud
_WIDGET_STANDARD = scoped_enum(QgsProcessingGui, "WidgetType", "Standard")
_POINT_CLOUD_FILES = "Point clouds (*.las *.laz *.LAS *.LAZ)"


# The QGIS message bar shows about one line of text: a longer reason of a
# failed run is opened by its "Show more" button (QgsMessageBar shows the
# text, then the reason in full).
_BAR_TEXT_LIMIT = 90
_BAR_LONG_REFUSAL = "The run did not complete. The reason is in the panel, and under Show more."


def _first_error(errors) -> str:
    """The first error of a run, every line of it, without a Python trace."""
    for error in errors:
        lines = []
        for line in str(error).splitlines():
            if line.strip().startswith("Traceback"):
                break
            if line.strip():
                lines.append(line.strip())
        if lines:
            return " ".join(lines)
    return ""


def _same_path(left, right) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


class PointCloudList(QWidget):
    """Several point clouds in one list: loaded layers and files.

    "Add layers" offers the point clouds of the project (all of them at
    once, or one by one), "Add files" a file dialog that takes several
    files, and files dropped on the list are added too. Every entry is the
    path of a LAS / LAZ file, listed once."""

    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setMinimumHeight(60)
        self.list.setMaximumHeight(120)
        self.list.setToolTip("The other tiles of the survey. Add loaded point clouds or files, "
                             "or drop files here.")
        self.list.itemSelectionChanged.connect(self._update)
        box.addWidget(self.list)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.layers_button = QToolButton()
        self.layers_button.setText("Add layers")
        self.layers_button.setToolTip("Add point clouds loaded in the project")
        self.layers_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.layers_menu = QMenu(self.layers_button)
        self.layers_menu.aboutToShow.connect(self._fill_layers_menu)
        self.layers_button.setMenu(self.layers_menu)
        row.addWidget(self.layers_button)
        self.files_button = QToolButton()
        self.files_button.setText("Add files…")
        self.files_button.setToolTip("Add LAS / LAZ files (several can be chosen at once)")
        self.files_button.clicked.connect(self._browse)
        row.addWidget(self.files_button)
        self.remove_button = QToolButton()
        self.remove_button.setText("Remove")
        self.remove_button.setToolTip("Remove the selected tiles from the list")
        self.remove_button.clicked.connect(self._remove_selected)
        row.addWidget(self.remove_button)
        self.clear_button = QToolButton()
        self.clear_button.setText("Clear")
        self.clear_button.setToolTip("Empty the list")
        self.clear_button.clicked.connect(lambda: self.set_paths([]))
        row.addWidget(self.clear_button)
        row.addStretch(1)
        self.count = QLabel()
        row.addWidget(self.count)
        box.addLayout(row)
        self.setAcceptDrops(True)
        self._update()

    # ------------------------------------------------------------------
    def paths(self) -> list:
        return [self.list.item(row).data(Qt.ItemDataRole.UserRole)
                for row in range(self.list.count())]

    def set_paths(self, paths) -> None:
        self.list.clear()
        self.add_paths(paths or [], notify=False)
        self._update()
        self.changed.emit()

    def add_paths(self, paths, notify=True) -> int:
        """Add the LAS / LAZ files among ``paths`` that are not listed yet."""
        present = self.paths()
        added = 0
        file_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        for path in paths:
            path = str(path or "").split("|")[0]
            if (not path or not path.lower().endswith((".las", ".laz"))
                    or any(_same_path(path, other) for other in present)):
                continue
            item = QListWidgetItem(file_icon, Path(path).name)
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.list.addItem(item)
            present.append(path)
            added += 1
        if notify and added:
            self._update()
            self.changed.emit()
        return added

    def _update(self):
        count = self.list.count()
        self.count.setText("No tile" if count == 0 else f"{count} tile{'s' if count > 1 else ''}")
        self.remove_button.setEnabled(bool(self.list.selectedItems()))
        self.clear_button.setEnabled(count > 0)

    def _loaded(self) -> list:
        """(name, file) of every point cloud of the project that reads a LAS / LAZ file."""
        from qgis.core import QgsPointCloudLayer
        found = []
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsPointCloudLayer):
                file = layer_file(layer)
                if file and not any(_same_path(file, other) for _name, other in found):
                    found.append((layer.name(), file))
        return sorted(found, key=lambda entry: entry[0].lower())

    def _fill_layers_menu(self):
        self.layers_menu.clear()
        loaded = self._loaded()
        if not loaded:
            action = self.layers_menu.addAction("No point cloud is loaded in the project")
            action.setEnabled(False)
            return
        listed = self.paths()
        every = self.layers_menu.addAction(f"All loaded point clouds ({len(loaded)})")
        every.triggered.connect(lambda _checked=False: self.add_paths(f for _n, f in loaded))
        self.layers_menu.addSeparator()
        for name, file in loaded:
            action = self.layers_menu.addAction(name)
            action.setToolTip(file)
            action.setEnabled(not any(_same_path(file, other) for other in listed))
            action.triggered.connect(lambda _checked=False, f=file: self.add_paths([f]))

    def _browse(self):
        settings = QgsSettings()
        key = f"{SETTINGS_PREFIX}/tools/last_folder"
        start = str(settings.value(key, "") or "")
        chosen, _selected = QFileDialog.getOpenFileNames(
            self, "Tiles of the survey (LAS / LAZ)", start, _POINT_CLOUD_FILES)
        if chosen:
            settings.setValue(key, os.path.dirname(chosen[0]))
            self.add_paths(chosen)

    def _remove_selected(self):
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self._update()
        self.changed.emit()

    # ---- files dropped on the list --------------------------------------
    @staticmethod
    def _dropped(event) -> list:
        data = event.mimeData()
        if data is None or not data.hasUrls():
            return []
        return [url.toLocalFile() for url in data.urls()
                if url.toLocalFile().lower().endswith((".las", ".laz"))
                and os.path.isfile(url.toLocalFile())]

    def dragEnterEvent(self, event):  # noqa: N802 - Qt API
        if self._dropped(event):
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802 - Qt API
        files = self._dropped(event)
        if files:
            self.add_paths(files)
            event.acceptProposedAction()


# Output proposed when the user leaves the destination empty: next to the
# input file instead of a temporary folder that QGIS deletes on exit.
# algorithm id -> {destination parameter: (input parameter, name pattern)}.
# A run in progress keeps its task, context, feedback and algorithm alive
# here until the task has ended, also when its panel is deleted meanwhile
# (plugin reloaded or upgraded during a run): the worker thread uses them.
_RUNNING = set()


class _Run:
    def __init__(self, task, context, feedback, algorithm):
        self.task, self.context, self.feedback, self.algorithm = (
            task, context, feedback, algorithm)
        _RUNNING.add(self)
        task.taskCompleted.connect(self.release)
        task.taskTerminated.connect(self.release)

    def release(self, *_args):
        _RUNNING.discard(self)


DEFAULT_OUTPUTS = {
    "aeriallidar:classfrompolygons": {"OUTPUT": ("INPUT", "{stem}_classes.laz")},
    "aeriallidar:buildingfootprints": {"OUTPUT": ("INPUT", "{stem}_footprints")},
    "aeriallidar:buildings3d": {"OUTPUT": ("INPUT", "{stem}_buildings3d")},
    "aeriallidar:forestinventory": {"OUTPUT": ("INPUT", "{stem}_forest")},
    "aeriallidar:woodleafseparation": {"OUTPUT": ("INPUT", "{stem}_wood_leaf.laz")},
    "aeriallidar:profiles": {"OUTPUT": ("INPUT", "{stem}_profiles")},
    "aeriallidar:treesegmentation": {"OUTPUT": ("INPUT", "{stem}_trees.laz")},
    "aeriallidar:powerlineclearance": {"OUTPUT": ("INPUT", "{stem}_powerlines")},
}

# Files a tool writes next to its output file, named after it: a proposed
# output is free only when they are free too (Tree segmentation writes
# <output name>_trees.gpkg).
COMPANIONS = {
    "aeriallidar:treesegmentation": {"OUTPUT": ("{name}_trees.gpkg",)},
}


# The file that says that a folder holds a result of the tool, for the tools
# that would replace it without a word: a folder the panel proposes for them is
# a free one, like a file. (The others keep their folder: they refuse to
# replace layers that are loaded, or carry over what was written by hand.)
RESULT_RECORDS = {
    "aeriallidar:forestinventory": "*_run.json",
    "aeriallidar:profiles": "run.json",
}


def holds_result(algorithm_id, folder) -> bool:
    """Whether ``folder`` holds a result of the tool ``algorithm_id``."""
    pattern = RESULT_RECORDS.get(algorithm_id)
    try:
        return bool(pattern) and next(Path(folder).glob(pattern), None) is not None
    except OSError:
        return False


# A button some tools have next to Run: (text, tooltip, the file that says
# that a folder holds a result it can open). The plugin says what it does.
RESULT_BUTTONS = {
    "aeriallidar:powerlineclearance": (
        "Check conductors",
        "Open a result span by span, in profile and in cross-section: approve, correct or add "
        "conductors, then measure again", "powerline_state.json"),
}


class _Feedback(QgsProcessingFeedback):
    """Passes the algorithm's messages to the panel. The algorithm runs in
    a worker thread; Qt delivers these signals in the panel's thread."""

    message = pyqtSignal(str, str)          # kind (info, warning, error, console), text

    def pushInfo(self, info):  # noqa: N802
        self.message.emit("info", str(info))
        super().pushInfo(info)

    def pushWarning(self, warning):  # noqa: N802
        self.message.emit("warning", str(warning))
        super().pushWarning(warning)

    def reportError(self, error, fatalError=False):  # noqa: N802,N803
        self.message.emit("error", str(error))
        super().reportError(error, fatalError)

    def pushConsoleInfo(self, info):  # noqa: N802
        self.message.emit("console", str(info))
        super().pushConsoleInfo(info)

    def pushCommandInfo(self, info):  # noqa: N802
        self.message.emit("console", str(info))
        super().pushCommandInfo(info)

    def pushDebugInfo(self, info):  # noqa: N802
        self.message.emit("console", str(info))
        super().pushDebugInfo(info)


class _ContextGenerator(QgsProcessingContextGenerator):
    """Gives the parameter widgets a context of the current project."""

    def __init__(self):
        super().__init__()
        self._context = None

    def processingContext(self):  # noqa: N802
        if self._context is None:
            self._context = QgsProcessingContext()
            self._context.setProject(QgsProject.instance())
        return self._context


def _strip_file(value) -> str:
    """The file behind a layer parameter value (layer, layer id or path)."""
    if value is None:
        return ""
    layer = value if hasattr(value, "source") else QgsProject.instance().mapLayer(str(value))
    text = layer.source() if layer is not None else str(value)
    text = text.split("|")[0]
    return text if os.path.isfile(text) else ""


def _names_no_file(definition, value) -> bool:
    """A file to write that was typed as a folder or a drive ("E:", "results/", "..", or a
    complete path that is a folder). The tools would name the file after that folder, and
    replace one of that name."""
    text = str(value or "")
    return (isinstance(definition, QgsProcessingParameterFileDestination) and bool(text)
            and text != "TEMPORARY_OUTPUT"
            and (os.path.basename(text) in ("", ".", "..") or (os.path.isabs(text) and os.path.isdir(text))))


class ToolDock(QDockWidget):
    """Panel of the Processing algorithm ``algorithm_id``."""

    result_requested = pyqtSignal(str)          # folder of a result to open (RESULT_BUTTONS)
    completed = pyqtSignal(bool, str)           # a run ended: succeeded, its output folder

    def __init__(self, iface, algorithm_id, title, summary, icon, parent=None):
        super().__init__(title, parent or iface.mainWindow())
        self.iface = iface
        self.algorithm_id = algorithm_id
        self.title = title
        self.setObjectName("AerialLidarTool_" + algorithm_id.split(":")[-1])
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)
        self.algorithm = QgsApplication.processingRegistry().createAlgorithmById(algorithm_id)
        if self.algorithm is None:
            raise RuntimeError(
                f"The Processing algorithm '{algorithm_id}' is not registered. Enable the "
                "Processing plugin (Plugins > Manage and Install Plugins) and restart QGIS.")
        self.wrappers = {}
        self.inputs = {}                # file parameters shown as a point-cloud row
        self.tile_lists = {}            # several point clouds, shown as a list
        self._generator = _ContextGenerator()
        self._task = None
        self._context = None
        self._feedback = None
        self._parameters = {}
        self._warnings = []
        self._errors = []
        self._proposed = {}
        self._typed = {}                # output: (as typed, the complete path the panel made of it)
        self.form_at_last_run = None               # (what the form held, the output folder) of the last good run
        self._form_then = None
        self._started = 0.0
        self._output_folder = ""
        self._once = {}                 # values of a single run (run_with)
        self._draw_tool = None          # map tool of a "Draw on the map" button
        self._draw_buttons = {}
        self._build(summary, icon)

    # ------------------------------------------------------------------
    # Form
    # ------------------------------------------------------------------
    def _secondary(self, widget) -> None:
        """Muted text, following the theme (gui.theme)."""
        from . import theme
        theme.set_muted(widget)

    def _shape_options(self, widget, options, layout) -> None:
        """A list parameter whose metadata names options that are not ready
        (greyed out, cannot be chosen) and a text per option, shown under
        the list for the chosen one."""
        combo = widget if isinstance(widget, QComboBox) else widget.findChild(QComboBox)
        if combo is None:
            return
        model = combo.model()
        for index in options.get("disabled", ()):
            item = model.item(index) if hasattr(model, "item") else None
            if item is not None and index < combo.count():
                item.setEnabled(False)
        details = list(options.get("details", ()))
        if not details:
            return
        note = QLabel()
        note.setWordWrap(True)
        self._secondary(note)
        layout.addWidget(note)

        def show(index):
            note.setText(details[index] if 0 <= index < len(details) else "")

        combo.currentIndexChanged.connect(show)
        show(combo.currentIndex())

    # ---- a line parameter that can be drawn on the map ------------------
    def _add_draw_button(self, name, options, layout) -> None:
        """Under a line parameter whose metadata asks for it: a button that
        draws one line on the map and makes it the value of the parameter."""
        button = QToolButton()
        button.setText("Draw on the map")
        button.setCheckable(True)
        button.setToolTip(
            "Draw the line on the map: click its points, right-click (or Enter) to finish, "
            "Backspace takes the last point back, Esc gives up. The line replaces the one "
            "drawn before. Its direction sets the left and right sides.")
        hint = QLabel("Click the points of the line on the map. Right-click to finish, "
                      "Esc to give up.")
        hint.setWordWrap(True)
        self._secondary(hint)
        hint.setVisible(False)
        button.toggled.connect(
            lambda checked, n=name, o=dict(options): self._toggle_drawing(n, o, checked))
        layout.addWidget(button)
        layout.addWidget(hint)
        self._draw_buttons[name] = (button, hint)

    def _toggle_drawing(self, name, options, checked) -> None:
        canvas = self.iface.mapCanvas()
        if not checked:
            tool, self._draw_tool = self._draw_tool, None
            if tool is not None:
                tool.dispose()
                if canvas.mapTool() is tool:
                    canvas.unsetMapTool(tool)
            self._draw_buttons[name][1].setVisible(False)
            return
        from .line_draw_tool import LineDrawTool
        tool = LineDrawTool(canvas)
        tool.drawn.connect(lambda geometry, n=name, o=options: self.line_drawn(n, o, geometry))
        tool.stopped.connect(lambda n=name: self._drawing_stopped(n))
        self._draw_tool = tool
        self._draw_buttons[name][1].setVisible(True)
        canvas.setMapTool(tool)

    def _drawing_stopped(self, name) -> None:
        """The map has another tool (the user picked one, or the line is done)."""
        try:
            button = self._draw_buttons[name][0]
            if button.isChecked():
                button.setChecked(False)
        except RuntimeError:
            _LOG.debug("The panel no longer exists", exc_info=True)

    def line_drawn(self, name, options, geometry) -> None:
        """Keep the drawn line in its layer and make it the value of ``name``."""
        from .line_draw_tool import store_drawn_line
        canvas = self.iface.mapCanvas()
        crs = canvas.mapSettings().destinationCrs()
        layer = store_drawn_line(QgsProject.instance(), geometry, crs,
                                 str(options.get("layer") or "Drawn line"))
        try:
            self.set_value(name, layer.id())
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        button = self._draw_buttons[name][0]
        if button.isChecked():
            button.setChecked(False)
        if self._task is None:
            self._set_status(f"Line drawn ({geometry.length():,.1f} map units long, "
                             f"{len(geometry.asPolyline())} points). It is the layer "
                             f"'{layer.name()}'.")

    def _build(self, summary, icon):
        from .main_panel import _qgis_icon
        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(8, 8, 8, 8)
        box.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(6)
        picture = QLabel()
        picture.setPixmap(icon.pixmap(22, 22))
        picture.setFixedSize(22, 22)
        head.addWidget(picture, 0, Qt.AlignmentFlag.AlignTop)
        self.header_picture = picture
        text = QVBoxLayout()
        text.setSpacing(1)
        name = QLabel(self.title)
        font = name.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() + 1.0)
        name.setFont(font)
        text.addWidget(name)
        line = QLabel(summary)
        line.setWordWrap(True)
        self._secondary(line)
        line.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        text.addWidget(line)
        head.addLayout(text, 1)
        self.help_button = QToolButton()
        self.help_button.setIcon(_qgis_icon("mActionHelpContents.svg",
                                            QStyle.StandardPixmap.SP_MessageBoxInformation))
        self.help_button.setAutoRaise(True)
        self.help_button.setCheckable(True)
        self.help_button.setToolTip("Show or hide the description of the tool")
        head.addWidget(self.help_button, 0, Qt.AlignmentFlag.AlignTop)
        box.addLayout(head)

        self.help_text = QTextBrowser()
        self.help_text.setOpenExternalLinks(True)
        self.help_text.setHtml(self.algorithm.shortHelpString())
        self.help_text.setMinimumHeight(220)
        self.help_text.setVisible(False)
        self.help_button.toggled.connect(self.help_text.setVisible)
        box.addWidget(self.help_text)

        widget_context = QgsProcessingParameterWidgetContext()
        widget_context.setProject(QgsProject.instance())
        try:
            widget_context.setMapCanvas(self.iface.mapCanvas())
            widget_context.setMessageBar(self.iface.messageBar())
            widget_context.setBrowserModel(self.iface.browserModel())
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

        main_group = QGroupBox("Parameters")
        main_layout = QVBoxLayout(main_group)
        advanced_group = QgsCollapsibleGroupBox("Advanced parameters")
        advanced_group.setCollapsed(True)
        advanced_layout = QVBoxLayout(advanced_group)
        has_advanced = False
        context = self._generator.processingContext()
        for definition in self.algorithm.parameterDefinitions():
            if definition.flags() & _FLAG_HIDDEN:
                continue
            if (isinstance(definition, QgsProcessingParameterFile)
                    and ".las" in (definition.fileFilter() or "").lower()):
                # A point cloud: one row with the loaded layers and a browse button.
                chooser = PointCloudInput(definition.fileFilter())
                layout = advanced_layout if definition.flags() & _FLAG_ADVANCED else main_layout
                title = QLabel(definition.description())
                title.setWordWrap(True)
                layout.addWidget(title)
                layout.addWidget(chooser)
                chooser.changed.connect(self._prefill_outputs)
                self.inputs[definition.name()] = chooser
                continue
            if (isinstance(definition, QgsProcessingParameterMultipleLayers)
                    and definition.layerType() == _POINT_CLOUD):
                # Several point clouds: a list of loaded layers and files.
                tiles = PointCloudList()
                layout = advanced_layout if definition.flags() & _FLAG_ADVANCED else main_layout
                title = QLabel(definition.description())
                title.setWordWrap(True)
                layout.addWidget(title)
                layout.addWidget(tiles)
                tiles.changed.connect(self._prefill_outputs)
                self.tile_lists[definition.name()] = tiles
                continue
            wrapper = QgsGui.processingGuiRegistry().createParameterWidgetWrapper(
                definition, _WIDGET_STANDARD)
            if wrapper is None:
                raise RuntimeError(
                    f"QGIS has no widget for the parameter '{definition.name()}' "
                    f"({definition.type()}) of {self.algorithm_id}.")
            wrapper.setWidgetContext(widget_context)
            wrapper.registerProcessingContextGenerator(self._generator)
            widget = wrapper.createWrappedWidget(context)
            label = wrapper.createWrappedLabel()
            advanced = bool(definition.flags() & _FLAG_ADVANCED)
            layout = advanced_layout if advanced else main_layout
            has_advanced = has_advanced or advanced
            if label is not None:
                if isinstance(label, QLabel):
                    label.setWordWrap(True)
                layout.addWidget(label)
            if widget is not None:
                widget.setToolTip(definition.toolTip() if hasattr(definition, "toolTip") else "")
                layout.addWidget(widget)
                options = (definition.metadata() or {}).get("alc_options")
                if options:
                    self._shape_options(widget, options, layout)
                draw = (definition.metadata() or {}).get("alc_draw_line")
                if draw:
                    self._add_draw_button(definition.name(), draw, layout)
            self.wrappers[definition.name()] = wrapper
        every = list(self.wrappers.values())
        for wrapper in every:
            wrapper.postInitialize(every)
        box.addWidget(main_group)
        if has_advanced:
            box.addWidget(advanced_group)
        box.addStretch(1)
        # A long list entry or checkbox text must not widen the panel
        # beyond the dock (the right part would be cut off).
        for combo in content.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for check in content.findChildren(QCheckBox):
            check.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            if not check.toolTip():
                check.setToolTip(check.text())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)

        foot = QFrame()
        foot.setFrameShape(QFrame.Shape.StyledPanel)
        bottom = QVBoxLayout(foot)
        bottom.setContentsMargins(8, 6, 8, 8)
        bottom.setSpacing(4)
        # Plain text that can be selected. It may name a file or a folder: a
        # word longer than the line is broken where the line ends.
        from ..widgets.panel_messages import WrappedText
        self.status = WrappedText("Ready", plain=True)
        self._secondary(self.status)
        bottom.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.hide()
        bottom.addWidget(self.progress)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        self.log_button = QToolButton()
        self.log_button.setText("Log")
        self.log_button.setCheckable(True)
        self.log_button.setAutoRaise(True)
        self.log_button.setToolTip("Show or hide the messages of the run")
        row.addWidget(self.log_button)
        self.folder_button = QToolButton()
        self.folder_button.setIcon(_qgis_icon("mActionFileOpen.svg",
                                              QStyle.StandardPixmap.SP_DirOpenIcon))
        self.folder_button.setAutoRaise(True)
        self.folder_button.setToolTip("Open the output folder")
        self.folder_button.setEnabled(False)
        self.folder_button.clicked.connect(self._open_folder)
        row.addWidget(self.folder_button)
        self.result_button = None
        if self.algorithm_id in RESULT_BUTTONS:
            text, tip, _marker = RESULT_BUTTONS[self.algorithm_id]
            self.result_button = QPushButton(text)
            self.result_button.setToolTip(tip)
            self.result_button.clicked.connect(self._open_result)
            row.addWidget(self.result_button)
        self.run_button = QPushButton(
            _qgis_icon("mActionStart.svg", QStyle.StandardPixmap.SP_MediaPlay), "Run")
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self._run)
        row.addWidget(self.run_button)
        bottom.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("The messages of the run appear here.")
        self.log.setMinimumHeight(130)
        self.log.setMaximumHeight(260)
        self.log.setVisible(False)
        self.log_button.toggled.connect(self.log.setVisible)
        bottom.addWidget(self.log)

        frame = QWidget()
        stack = QVBoxLayout(frame)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(0)
        stack.addWidget(scroll, 1)
        stack.addWidget(foot)
        self.setWidget(frame)
        self.setMinimumWidth(360)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def _set_status(self, text, colour=None):
        self.status.setText(text)
        if colour:
            # Readable on the theme, and coloured again when the theme changes.
            from . import theme
            theme.set_tone(self.status, colour)
        else:
            self._secondary(self.status)

    def parameter_values(self) -> dict:
        """What the form holds, as the algorithm's parameter dictionary."""
        values = {name: chooser.path() for name, chooser in self.inputs.items()}
        for name, tiles in self.tile_lists.items():
            values[name] = tiles.paths() or None
        for name, wrapper in self.wrappers.items():
            value = wrapper.parameterValue()
            if isinstance(value, QgsProcessingOutputLayerDefinition):
                value = value.sink.staticValue() or value
            values[name] = value
        return values

    def parameter_names(self) -> list:
        return list(self.inputs) + list(self.tile_lists) + list(self.wrappers)

    def set_value(self, name: str, value) -> None:
        """Fill the field of parameter ``name`` (tests, scripts)."""
        if name in self.inputs:
            self.inputs[name].set_path(value)
        elif name in self.tile_lists:
            if isinstance(value, str):
                value = [part for part in value.split(";") if part.strip()]
            self.tile_lists[name].set_paths(list(value or []))
        else:
            self.wrappers[name].setParameterValue(value, self._generator.processingContext())

    def _propose_outputs(self, values: dict) -> list:
        """Fill empty destinations next to the input file, and place a path
        typed without its beginning ("results/line_5") there too; a bare name
        is completed by QGIS, with the output folder of the Processing options.
        A drive that was typed is kept ("E:results" is E:\\results). Returns the
        messages to show (which path was chosen)."""
        notes = []
        for name, (source, pattern) in DEFAULT_OUTPUTS.get(self.algorithm_id, {}).items():
            definition = self.algorithm.parameterDefinition(name)
            if not isinstance(definition, (QgsProcessingParameterFileDestination,
                                           QgsProcessingParameterFolderDestination)):
                continue
            current = values.get(name)
            # (Without the quotation marks that "Copy as path" of Windows puts around it.)
            text = "" if current is None else str(current).strip().strip('"').strip()
            # A value the panel proposed itself is not the user's choice: it
            # is proposed again (for the current input, and never over a file
            # that exists).
            typed, placed = self._typed.get(name, ("", ""))
            if placed and text == placed:
                text = typed                    # placed by the panel: again for the current input
            chosen = bool(text) and text != "TEMPORARY_OUTPUT" and text != self._proposed.get(name)
            drive, rest = os.path.splitdrive(text)
            if chosen and drive and not os.path.isabs(text):
                text = drive + os.sep + rest
            if chosen and _names_no_file(definition, text):
                values[name] = text             # refused when the run starts
                continue
            if chosen and os.path.isabs(text):
                if text != str(current):
                    self._fill(name, text)
                values[name] = text
                continue
            origin = _strip_file(values.get(source))
            if not origin:
                # No single input: the first of the tiles names the output.
                origin = next((_strip_file(entry) for tiles in self.tile_lists
                               for entry in (values.get(tiles) or []) if _strip_file(entry)), "")
            if chosen:
                # Not in the folder QGIS was started in, which nobody sees.
                checked = str(values.get("REVIEW") or "")          # a result that is measured again
                beside = os.path.dirname(origin or (checked if os.path.isdir(checked) else ""))
                if beside:
                    placed = os.path.normpath(os.path.join(beside, text))
                    self._typed[name] = (text, placed)
                    values[name] = placed
                    if str(current).strip() != placed:
                        self._fill(name, placed)
                        notes.append(f"Output '{text}': using {placed}, next to the "
                                     f"{'point cloud' if origin else 'result that is measured again'}")
                continue
            if not origin:
                continue
            origin = Path(origin)
            stem = origin.name
            for ending in (".copc.laz", ".laz", ".las"):
                if stem.lower().endswith(ending):
                    stem = stem[: -len(ending)]
                    break
            if ".qgis-view" in stem:
                stem = stem.split(".")[0]
            companions = COMPANIONS.get(self.algorithm_id, {}).get(name, ())

            def files_of(path):
                return [path] + [path.with_name(companion.format(name=path.stem))
                                 for companion in companions]

            def taken(path):
                if isinstance(definition, QgsProcessingParameterFileDestination):
                    return any(file.exists() for file in files_of(path))
                return holds_result(self.algorithm_id, path)

            target, earlier = origin.parent / pattern.format(stem=stem), ""
            number = 2
            while taken(target):
                # Never replace a file, or a result, the user did not name.
                earlier = str(target)
                target = origin.parent / pattern.format(stem=f"{stem}_{number}")
                number += 1
            values[name] = str(target)
            self._proposed[name] = str(target)
            if str(target) == text:
                continue
            self._fill(name, str(target))
            also = [path.name for path in files_of(target)[1:]]
            kept = ("" if not earlier or isinstance(definition, QgsProcessingParameterFileDestination) else
                    f". {Path(earlier).name} holds an earlier result, which stays as it is: to replace "
                    "it, choose that folder yourself")
            notes.append(f"Output not set: using {target}"
                         + (f" (and {', '.join(also)} next to it)" if also else "") + kept)
        return notes

    def _fill(self, name, path):
        try:
            self.set_value(name, path)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    def _prefill_outputs(self):
        if self._task is None:
            try:
                self._propose_outputs(self.parameter_values())
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)

    def _run(self):
        if self._task is not None:
            return
        values = self.parameter_values()
        self._form_then = dict(values)
        if self._once:
            values.update(self._once)
            notes = []
        else:
            notes = self._propose_outputs(values)
            for name, value in values.items():
                definition = self.algorithm.parameterDefinition(name)
                if _names_no_file(definition, value):
                    self._set_status(f"'{definition.description()}' is a folder ({value}), not a file: "
                                     "add the name of the file to write.", "#c62828")
                    return
        algorithm = self.algorithm.create()
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        try:
            from processing.tools import dataobjects
            context = dataobjects.createContext()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        ok, message = algorithm.checkParameterValues(values, context)
        if not ok:
            point_clouds = list(self.inputs) + list(self.tile_lists)
            if message and self.tile_lists and not any(values.get(name) for name in point_clouds):
                # One point cloud or several, and none given: the algorithm says what to fill.
                self._set_status(message, "#c62828")
                return
            self._set_status(self._parameter_problem(algorithm, values, context, message),
                             "#c62828")
            return
        feedback = _Feedback()
        feedback.message.connect(self._on_message)
        # A method of the panel, not a closure: shutdown() disconnects it, so
        # a progress report that arrives after the panel is gone touches nothing.
        feedback.progressChanged.connect(self._on_progress)
        self._context, self._feedback, self._parameters = context, feedback, values
        self._algorithm_run = algorithm
        self._warnings = []
        self._errors = []
        self._output_folder = ""
        for name, value in values.items():
            definition = algorithm.parameterDefinition(name)
            if isinstance(definition, QgsProcessingParameterFolderDestination) and value:
                self._output_folder = str(value)
            elif isinstance(definition, QgsProcessingParameterFileDestination) and value:
                self._output_folder = os.path.dirname(str(value))
        self.log.clear()
        for note in notes:
            self._append("info", note)
        # Where the result goes, however it was typed: QGIS completes a bare name itself.
        for name, value in values.items():
            if (isinstance(algorithm.parameterDefinition(name), (QgsProcessingParameterFileDestination,
                                                                 QgsProcessingParameterFolderDestination))
                    and value and value != "TEMPORARY_OUTPUT" and not any(str(value) in note for note in notes)):
                self._append("info", f"Output: {os.path.abspath(str(value))}")
        self.progress.setValue(0)
        self.progress.show()
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._set_status("Running...")
        self._started = time.monotonic()
        task = QgsProcessingAlgRunnerTask(algorithm, values, context, feedback)
        task.executed.connect(self._on_executed)
        run = _Run(task, context, feedback, algorithm)
        self._task = task
        if not QgsApplication.taskManager().addTask(task):
            # QGIS did not take the task: nothing runs, the panel goes back
            # to its idle state and says so.
            run.release()
            self._run_not_started("QGIS did not accept the task. Nothing was run. Try again.")

    def _run_not_started(self, reason: str):
        """The task could not be queued: back to the idle state, with the reason."""
        task, feedback = self._task, self._feedback
        self._task = None
        if task is not None:
            try:
                task.executed.disconnect(self._on_executed)
            except (TypeError, RuntimeError):
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._disconnect_feedback(feedback)
        self._feedback = None
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.hide()
        self._append("error", reason)
        self._set_status(reason, "#c62828")
        self._push_failure(reason)

    def _on_progress(self, value):
        try:
            self.progress.setValue(int(value))
        except RuntimeError:
            # The panel was deleted (plugin unloaded) while the task reported.
            _LOG.debug("Progress for a panel that no longer exists", exc_info=True)

    def _disconnect_feedback(self, feedback) -> None:
        """Stop listening to the feedback of a run (its messages and progress)."""
        if feedback is None:
            return
        for signal, slot in ((feedback.message, self._on_message),
                             (feedback.progressChanged, self._on_progress)):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                _LOG.debug("Ignored non-fatal error", exc_info=True)

    @staticmethod
    def _parameter_problem(algorithm, values, context, message) -> str:
        """Which field is empty or wrong, in the words of the form."""
        for definition in algorithm.parameterDefinitions():
            if definition.checkValueIsAcceptable(values.get(definition.name()), context):
                continue
            value = values.get(definition.name())
            label = definition.description()
            if value in (None, "") or str(value).strip() == "":
                return f"Fill in '{label}'."
            return f"'{label}': this value cannot be used ({value})."
        return message or "A parameter is missing or wrong."

    def _result_summary(self, results) -> str:
        """The numbers the algorithm returns, in the words of its outputs."""
        from qgis.core import QgsProcessingOutputNumber
        parts = []
        for output in self.algorithm.outputDefinitions():
            if not isinstance(output, QgsProcessingOutputNumber):
                continue
            value = (results or {}).get(output.name())
            if isinstance(value, (int, float)):
                parts.append(f"{output.description()}: {int(value):,}")
        return ". ".join(parts) + ("." if parts else "")

    def _cancel(self):
        if self._feedback is not None:
            self._append("info", "Cancel requested...")
            self._feedback.cancel()
        if self._task is not None:
            # A tool may need a while to stop (it clears or puts back files).
            self.cancel_button.setEnabled(False)
            self._set_status("Cancelling...")
            try:
                self._task.cancel()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)

    def _append(self, kind, text):
        if kind in ("warning", "error"):
            # On the background of the log itself, which a theme may give
            # another colour than the panel.
            from . import theme
            palette = self.log.palette()
            paper = palette.color(QPalette.ColorRole.Base)
            ink = palette.color(QPalette.ColorRole.Text)
            if paper.alpha() < 255:
                # A theme that leaves the log transparent: the panel shows through.
                ink, paper = theme.surface()
            colour = theme.tone("#b26a00" if kind == "warning" else "#c62828", ink, paper).name()
            start = "Warning: " if kind == "warning" else ""
            self.log.appendHtml(f"<span style='color:{colour};'>{start}{html.escape(text)}</span>")
        else:
            self.log.appendPlainText(text)

    def _on_message(self, kind, text):
        self._append(kind, text)
        if kind == "warning":
            self._warnings.append(text)
        elif kind == "error":
            self._errors.append(text)
        if self._task is None or kind == "console":
            return
        if self._feedback is not None and self._feedback.isCanceled():
            return                              # "Cancelling..." stays until the run has ended
        line = next((part.strip() for part in reversed(text.splitlines()) if part.strip()), "")
        if line:
            self._set_status(line if len(line) <= 140 else line[:137] + "...")

    def _on_executed(self, successful, results):
        self._finish(successful, results)
        if successful:
            self.form_at_last_run = (self._form_then, self._output_folder)
        self.completed.emit(bool(successful), self._output_folder)

    def _finish(self, successful, results):
        algorithm, context, feedback = self._algorithm_run, self._context, self._feedback
        parameters = self._parameters
        self._task = None
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.hide()
        self.folder_button.setEnabled(bool(self._output_folder)
                                      and os.path.isdir(self._output_folder))
        seconds = int(round(time.monotonic() - self._started))
        if not successful:
            cancelled = feedback is not None and feedback.isCanceled()
            # In full: the status line wraps, however long the refusal is.
            reason = _first_error(self._errors)
            if cancelled:
                self._say_cancelled(reason)
                return
            self._set_status(reason or "The run failed: see the log.", "#c62828")
            self.log_button.setChecked(True)
            self._push_failure(reason)
            return
        summary = self._result_summary(results)
        self._errors = []
        try:
            loaded = load_results(algorithm, context, parameters, feedback)
        except Exception as exc:
            _LOG.exception("Loading the results failed")
            loaded = False
            self._errors.append(str(exc))
        if loaded is False or self._errors:
            reason = self._errors[0] if self._errors else "see the QGIS log"
            text = ("The result was written, but a layer could not be loaded into the "
                    f"project: {reason}")
            self._append("warning", text)
            self._warnings.append(text)
        if self._warnings:
            count = len(self._warnings)
            self._set_status(f"Finished in {seconds} s with {count} warning(s): read the "
                             f"log. {summary}".strip(), "#b26a00")
            self.log_button.setChecked(True)
            self._push_warnings("Finished")
        else:
            self._set_status(f"Finished in {seconds} s. {summary}".strip(), "#2e7d32")
            self.iface.messageBar().pushMessage(
                self.title, "Finished.", level=Qgis.MessageLevel.Success, duration=6)

    def _say_cancelled(self, reason):
        """The end of a cancelled run: what the tool says became of the
        results, and its warnings where they are seen. One of them can name
        the only copy of an earlier result."""
        text = reason or "Cancelled."
        if not text.lower().startswith("cancel"):
            text = f"Cancelled. {text}"
        if not self._warnings:
            self._set_status(text)
            return
        count = len(self._warnings)
        self._set_status(f"{text} {count} warning(s): read the log.", "#b26a00")
        self.log_button.setChecked(True)
        self._push_warnings("Cancelled")

    def _push_warnings(self, ended):
        """The warnings of a run that ``ended`` in the QGIS message bar."""
        count = len(self._warnings)
        if count == 1:
            # (The bar reads its text as HTML, and a warning can quote a file: "Show more" is plain text.)
            self.iface.messageBar().pushMessage(
                self.title, html.escape(f"{ended} with 1 warning: {self._warnings[0]}", quote=False),
                level=Qgis.MessageLevel.Warning, duration=0)
        else:
            # Every warning under the bar's "Show more" button, not only the first.
            self.iface.messageBar().pushMessage(
                self.title, html.escape(f"{ended} with {count} warnings. First: {self._warnings[0]}", quote=False),
                "\n\n".join(f"{number}. {text}" for number, text
                            in enumerate(self._warnings, 1)),
                level=Qgis.MessageLevel.Warning, duration=0)

    def _push_failure(self, reason):
        """The reason of a failed run in the QGIS message bar. The bar shows
        about one line: a longer reason goes under its "Show more" button,
        which opens it in full."""
        bar = self.iface.messageBar()
        level = Qgis.MessageLevel.Critical
        if not reason:
            bar.pushMessage(self.title, "The run failed. The reason is in the log of the panel.",
                            level=level, duration=0)
        elif len(reason) <= _BAR_TEXT_LIMIT:
            bar.pushMessage(self.title, html.escape(reason, quote=False), level=level, duration=0)
        else:
            bar.pushMessage(self.title, _BAR_LONG_REFUSAL, reason, level=level, duration=0)

    def _open_result(self):
        """Hand a result folder to the plugin: the one of the last run, the
        one of the form, or one the user picks."""
        marker = RESULT_BUTTONS[self.algorithm_id][2]
        candidates = [str(self.parameter_values().get("OUTPUT") or ""), self._output_folder]
        for folder in candidates:
            if folder and os.path.isfile(os.path.join(folder, marker)):
                self.result_requested.emit(folder)
                return
        folder = QFileDialog.getExistingDirectory(self, "Folder of a result", candidates[0] or "")
        if not folder:
            return
        if not os.path.isfile(os.path.join(folder, marker)):
            self._set_status(f"{folder} holds no result of this tool. Run the tool first, or choose the output "
                             "folder of an earlier run.", "#c62828")
            return
        self.result_requested.emit(folder)

    def run_with(self, values: dict) -> bool:
        """Run once with these values instead of those of the form, which
        stays as it is. False when a run is already going on."""
        if self._task is not None:
            self._set_status("A run is going on: wait for it to finish.", "#c62828")
            return False
        self._once = dict(values)
        try:
            self._run()
        finally:
            self._once = {}
        return self._task is not None

    def _open_folder(self):
        if self._output_folder and os.path.isdir(self._output_folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._output_folder))

    # ------------------------------------------------------------------
    def shutdown(self):
        """Stop a running task (the plugin is being unloaded)."""
        for button, _hint in self._draw_buttons.values():
            try:
                button.setChecked(False)        # gives the map its tool back
            except RuntimeError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        # The form no longer follows the project. QGIS deletes the panel a
        # little later but the Processing provider at once (plugin.unload):
        # a layer removed in between would make a field that depends on a
        # layer (Class from polygons, 3D buildings) ask its algorithm for the
        # id of that deleted provider, which ends QGIS.
        for wrapper in self.wrappers.values():
            try:
                wrapper.blockSignals(True)
            except RuntimeError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._cancel()
        # Messages and progress: a task that reports after this point (it
        # finishes the step under way first) no longer reaches the panel,
        # whose widgets are about to be deleted.
        self._disconnect_feedback(self._feedback)
        if self._task is not None:
            try:
                self._task.executed.disconnect(self._on_executed)
            except (TypeError, RuntimeError):
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._task = None
