"""One row to choose a point cloud: the loaded layers and a browse button.

The tools read a LAS / LAZ file. This widget offers, in a single list,
the point clouds already loaded in the project and the files browsed for,
with one "..." button next to it, like the layer rows of QGIS's own
dialogs. Whatever is chosen, the value is the path of the file: the tools
also work on files that QGIS cannot display. A file can be dropped on the
row too.
"""
import os
from pathlib import Path

from qgis.core import QgsApplication, QgsPointCloudLayer, QgsProject, QgsSettings
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QSizePolicy, QStyle, QToolButton, QWidget,
)

from ..config import SETTINGS_PREFIX
from ..utils.pointcloud_view import is_view_file

_PLACEHOLDER = "Select a loaded point cloud, or browse..."
_EXTENSIONS = (".las", ".laz")


def layer_file(layer) -> str:
    """The LAS / LAZ file a point-cloud layer reads ("" when it reads none:
    a remote or EPT source, or a display copy whose original is gone)."""
    source = layer.source().split("|")[0]
    if is_view_file(source):
        from ..processing.tool_common import primary_of_view
        try:
            source = str(primary_of_view(source))
        except FileNotFoundError:
            return ""
    if os.path.isfile(source) and source.lower().endswith(_EXTENSIONS):
        return source
    return ""


class PointCloudInput(QWidget):
    """Combo of the loaded point clouds and browsed files, plus "..."."""

    changed = pyqtSignal()

    def __init__(self, file_filter="Point clouds (*.las *.laz *.LAS *.LAZ)", parent=None):
        super().__init__(parent)
        self.file_filter = file_filter
        self._files = []                      # browsed or dropped, most recent first
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(8)
        self.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row.addWidget(self.combo, 1)
        self.button = QToolButton()
        self.button.setText("…")
        self.button.setToolTip("Browse for a LAS / LAZ file")
        self.button.clicked.connect(self._browse)
        row.addWidget(self.button)
        self.setAcceptDrops(True)
        self._rebuild()
        self.combo.currentIndexChanged.connect(self._on_index_changed)
        project = QgsProject.instance()
        project.layersAdded.connect(self._rebuild)
        project.layersRemoved.connect(self._rebuild)
        project.cleared.connect(self._rebuild)

    # ------------------------------------------------------------------
    def path(self) -> str:
        """The chosen file ("" when nothing is chosen)."""
        return str(self.combo.currentData() or "")

    def set_path(self, path) -> None:
        """Choose ``path``: the loaded layer reading it, else a file entry."""
        path = str(path or "")
        if path and self._index_of(path) < 0:
            self._files = [path] + [other for other in self._files if not self._same(other, path)]
            self._rebuild(select=path)
            return
        self.combo.setCurrentIndex(max(self._index_of(path), 0) if path else 0)

    @staticmethod
    def _same(left, right) -> bool:
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))

    def _index_of(self, path) -> int:
        for index in range(self.combo.count()):
            data = self.combo.itemData(index)
            if data and self._same(str(data), path):
                return index
        return -1

    def _rebuild(self, *_args, select=None):
        before = self.path()
        keep = select if select is not None else before
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem(_PLACEHOLDER, "")
        layer_icon = QgsApplication.getThemeIcon("/mIconPointCloudLayer.svg")
        listed = []
        for layer in QgsProject.instance().mapLayers().values():
            if not isinstance(layer, QgsPointCloudLayer):
                continue
            file = layer_file(layer)
            if not file or any(self._same(file, other) for other in listed):
                continue
            listed.append(file)
            self.combo.addItem(layer_icon, layer.name(), file)
            self.combo.setItemData(self.combo.count() - 1, file, Qt.ItemDataRole.ToolTipRole)
        files = [file for file in self._files
                 if os.path.isfile(file) and not any(self._same(file, other) for other in listed)]
        if listed and files:
            self.combo.insertSeparator(self.combo.count())
        file_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        for file in files:
            self.combo.addItem(file_icon, Path(file).name, file)
            self.combo.setItemData(self.combo.count() - 1, file, Qt.ItemDataRole.ToolTipRole)
        index = self._index_of(keep) if keep else 0
        self.combo.setCurrentIndex(max(index, 0))
        self.combo.blockSignals(False)
        self.combo.setToolTip(self.path() or "A LAS / LAZ file: a layer of the project, or "
                                             "a file chosen with the button on the right.")
        if self.path() != before:
            self.changed.emit()

    def _on_index_changed(self, _index):
        self.combo.setToolTip(self.path() or "A LAS / LAZ file: a layer of the project, or "
                                             "a file chosen with the button on the right.")
        self.changed.emit()

    def _browse(self):
        settings = QgsSettings()
        key = f"{SETTINGS_PREFIX}/tools/last_folder"
        start = os.path.dirname(self.path()) or str(settings.value(key, "") or "")
        chosen, _selected = QFileDialog.getOpenFileName(self, "Point cloud (LAS / LAZ)", start,
                                                        self.file_filter)
        if chosen:
            settings.setValue(key, os.path.dirname(chosen))
            self.set_path(chosen)

    # ---- a file dropped on the row -------------------------------------
    @staticmethod
    def _dropped_file(event) -> str:
        data = event.mimeData()
        if data is None or not data.hasUrls():
            return ""
        for url in data.urls():
            local = url.toLocalFile()
            if local and local.lower().endswith(_EXTENSIONS) and os.path.isfile(local):
                return local
        return ""

    def dragEnterEvent(self, event):  # noqa: N802 - Qt API
        if self._dropped_file(event):
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802 - Qt API
        local = self._dropped_file(event)
        if local:
            self.set_path(local)
            event.acceptProposedAction()
