"""Draw one line on the map with a few clicks, for a tool panel.

A map tool for the line parameter of a tool (the axis of the profiles):
left click adds a point (snapped as the project snaps), right click or
Enter ends the line, Backspace takes the last point back, Esc gives up.
The line goes into a temporary layer of the project made for it, which
the panel then selects as the value of the parameter. A new line replaces
the one drawn before; for several lines, or lines to keep, any line layer
of the project can be chosen instead.
"""
import logging

from qgis.core import (
    QgsFeature,
    QgsGeometry,
    QgsLineSymbol,
    QgsMarkerLineSymbolLayer,
    QgsMarkerSymbol,
    QgsPointXY,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
    QgsWkbTypes,
)
from qgis.gui import QgsMapTool, QgsRubberBand
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor

from ..utils.compat import scoped_enum

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _LINE = _Qgis.GeometryType.Line
except AttributeError:
    _LINE = scoped_enum(QgsWkbTypes, "GeometryType", "LineGeometry")

# Marks the layer that holds the drawn line, so that it is found again.
DRAWN_PROPERTY = "alc_drawn_line"
_COLOUR = "214,39,40,255"


class LineDrawTool(QgsMapTool):
    """Collects the points of one line on the map canvas."""

    drawn = pyqtSignal(object)      # QgsGeometry, in the CRS of the map
    stopped = pyqtSignal()          # the tool is no longer the tool of the map

    def __init__(self, canvas):
        super().__init__(canvas)
        self.points = []
        self.band = QgsRubberBand(canvas, _LINE)
        self.band.setColor(QColor(214, 39, 40))
        self.band.setWidth(2)
        self.setCursor(Qt.CursorShape.CrossCursor)

    # ---- what the mouse and the keys do ---------------------------------
    def add_point(self, point) -> None:
        point = QgsPointXY(point)
        if self.points and point == self.points[-1]:
            return                      # the second click of a double click
        self.points.append(point)
        self._show()

    def remove_last(self) -> None:
        if self.points:
            self.points.pop()
            self._show()

    def finish(self) -> bool:
        """End the line. False when it has fewer than two points yet."""
        if len(self.points) < 2:
            return False
        geometry = QgsGeometry.fromPolylineXY(self.points)
        self.clear()
        self.drawn.emit(geometry)
        return True

    def clear(self) -> None:
        self.points = []
        self._show()

    def _show(self, moving=None) -> None:
        points = list(self.points) + ([QgsPointXY(moving)] if moving is not None else [])
        if len(points) >= 2:
            self.band.setToGeometry(QgsGeometry.fromPolylineXY(points), None)
        else:
            self.band.reset(_LINE)

    # ---- QgsMapTool ------------------------------------------------------
    def _map_point(self, event):
        try:
            return event.snapPoint()
        except AttributeError:
            return self.toMapCoordinates(event.pos())

    def canvasReleaseEvent(self, event):  # noqa: N802 - QGIS API
        if event.button() == Qt.MouseButton.LeftButton:
            self.add_point(self._map_point(event))
        elif event.button() == Qt.MouseButton.RightButton:
            self.finish()

    def canvasMoveEvent(self, event):  # noqa: N802 - QGIS API
        if self.points:
            self._show(self._map_point(event))

    def keyPressEvent(self, event):  # noqa: N802 - QGIS API
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish()
        elif key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            self.remove_last()
        elif key == Qt.Key.Key_Escape:
            self.clear()
            self.canvas().unsetMapTool(self)
        else:
            return
        # The canvas must not act on the key as well (Backspace would
        # otherwise remove selected features of the active layer).
        event.ignore()

    def deactivate(self):
        self.clear()
        super().deactivate()
        self.stopped.emit()

    def dispose(self) -> None:
        """Take the rubber band off the map (the panel is going away)."""
        try:
            self.canvas().scene().removeItem(self.band)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)


def _style(layer) -> None:
    """A line with an arrow head at its end: the direction decides which
    side of an axis is the left one."""
    try:
        symbol = QgsLineSymbol.createSimple({"line_color": _COLOUR, "line_width": "0.7"})
        head = QgsMarkerSymbol.createSimple({
            "name": "filled_arrowhead", "size": "4", "color": _COLOUR,
            "outline_color": _COLOUR})
        marker = QgsMarkerLineSymbolLayer(True)
        try:
            marker.setPlacements(_Qgis.MarkerLinePlacement.LastVertex)
        except AttributeError:
            marker.setPlacement(scoped_enum(QgsMarkerLineSymbolLayer, "Placement", "LastVertex"))
        marker.setSubSymbol(head)
        symbol.appendSymbolLayer(marker)
        layer.setRenderer(QgsSingleSymbolRenderer(symbol))
    except Exception:
        _LOG.debug("The drawn line keeps the default style", exc_info=True)


def store_drawn_line(project, geometry, crs, title):
    """Put ``geometry`` (in ``crs``) into the layer of the drawn line of
    ``project`` as its only feature, and return that layer. The layer is
    made when the project has none (or one in another CRS, which is then
    replaced)."""
    layer = None
    for candidate in project.mapLayers().values():
        if candidate.customProperty(DRAWN_PROPERTY):
            if isinstance(candidate, QgsVectorLayer) and candidate.crs() == crs:
                layer = candidate
            else:
                project.removeMapLayer(candidate.id())
            break
    if layer is None:
        definition = "LineString?field=name:string(50)"
        if crs.isValid():
            definition += "&crs=" + (crs.authid() or "wkt:" + crs.toWkt())
        layer = QgsVectorLayer(definition, title, "memory")
        if crs.isValid() and layer.crs() != crs:
            layer.setCrs(crs)
        layer.setCustomProperty(DRAWN_PROPERTY, "1")
        _style(layer)
        project.addMapLayer(layer)
    provider = layer.dataProvider()
    provider.truncate()
    feature = QgsFeature(layer.fields())
    feature.setGeometry(geometry)
    feature.setAttributes(["A1"])
    provider.addFeatures([feature])
    layer.updateExtents()
    layer.triggerRepaint()
    return layer
