"""Icons of the toolbar buttons and panel headers (assets/icons/*.svg).

One file per tool: a thin outline drawn in one ink colour (``_INK``). The
icons are rendered here instead of being handed to Qt as files, for two
reasons. The ink is replaced by a light one when QGIS runs a dark theme, so
the outlines stay readable on both. And a classifier that the free plugin
does not run is drawn dimmed with the small padlock of ``lock.svg`` in its
corner, so the mark follows ``Classifier.locked`` in core/registry.py and
needs no second file.
"""
from pathlib import Path

from qgis.PyQt.QtCore import QByteArray, QRectF, Qt
from qgis.PyQt.QtGui import QIcon, QPainter, QPixmap
from qgis.PyQt.QtSvg import QSvgRenderer
from qgis.PyQt.QtWidgets import QApplication

ICON_DIR = Path(__file__).resolve().parent.parent / "assets" / "icons"

# Toolbar sizes QGIS offers (16 to 64), and their doubles for HiDPI screens.
_SIZES = (16, 20, 24, 32, 48, 64, 96, 128)
_INK = "#1F2937"          # the colour written in the files (light themes)
_INK_ON_DARK = "#E5E7EB"  # used instead on a dark theme
_LOCKED_OPACITY = 0.45
_cache = {}


def icon_path(name: str) -> str:
    return str(ICON_DIR / f"{name}.svg")


def ink() -> str:
    """The ink for the current theme: light on a dark window, dark otherwise."""
    app = QApplication.instance()
    if app is None:
        return _INK
    return _INK_ON_DARK if app.palette().window().color().lightness() < 128 else _INK


def _renderer(name: str, colour: str) -> QSvgRenderer:
    text = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8").replace(_INK, colour)
    return QSvgRenderer(QByteArray(text.encode("utf-8")))


def tool_icon(name: str, locked: bool = False) -> QIcon:
    """The icon ``name`` in the ink of the theme; dimmed, with the padlock, when ``locked``."""
    colour = ink()
    key = (name, locked, colour)
    if key in _cache:
        return _cache[key]
    try:
        base = _renderer(name, colour)
        lock = _renderer("lock", colour) if locked else None
    except OSError:
        return QIcon(icon_path(name))
    if not base.isValid() or (lock is not None and not lock.isValid()):
        return QIcon(icon_path(name))
    icon = QIcon()
    for size in _SIZES:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = QRectF(0, 0, size, size)
            if locked:
                painter.setOpacity(_LOCKED_OPACITY)
            base.render(painter, rect)
            if locked:
                # Clear the corner under the padlock, then draw it at full strength.
                unit = size / 24.0
                painter.setOpacity(1.0)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(Qt.GlobalColor.black)
                painter.drawRoundedRect(
                    QRectF(13.4 * unit, 12.6 * unit, 10.6 * unit, 11.4 * unit), 2.6 * unit, 2.6 * unit)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
                lock.render(painter, rect)
        finally:
            painter.end()
        icon.addPixmap(pixmap)
    if icon.isNull():
        return QIcon(icon_path(name))
    _cache[key] = icon
    return icon


def classifier_icon(classifier) -> QIcon:
    """Icon of a ``core.registry.Classifier`` (file named after its id)."""
    return tool_icon(classifier.id, locked=classifier.locked)
