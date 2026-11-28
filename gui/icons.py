"""Icons of the toolbar buttons and panel headers (assets/icons/*.svg).

One file per tool. A classifier that the free plugin does not run gets the
padlock of ``lock.svg`` painted over its icon at load time, so the mark
follows ``Classifier.locked`` in core/registry.py and needs no second file.
"""
from pathlib import Path

from qgis.PyQt.QtCore import QRect, Qt
from qgis.PyQt.QtGui import QIcon, QPainter, QPixmap

ICON_DIR = Path(__file__).resolve().parent.parent / "assets" / "icons"

# Toolbar sizes QGIS offers (16 to 64), and their doubles for HiDPI screens.
_SIZES = (16, 20, 24, 32, 48, 64, 96, 128)


def icon_path(name: str) -> str:
    return str(ICON_DIR / f"{name}.svg")


def tool_icon(name: str, locked: bool = False) -> QIcon:
    """The icon ``name``; with the padlock when ``locked``."""
    base = QIcon(icon_path(name))
    if not locked:
        return base
    lock = QIcon(icon_path("lock"))
    icon = QIcon()
    for size in _SIZES:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            rect = QRect(0, 0, size, size)
            base.paint(painter, rect)
            lock.paint(painter, rect)
        finally:
            painter.end()
        icon.addPixmap(pixmap)
    return base if icon.isNull() else icon


def classifier_icon(classifier) -> QIcon:
    """Icon of a ``core.registry.Classifier`` (file named after its id)."""
    return tool_icon(classifier.id, locked=classifier.locked)
