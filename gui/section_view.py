"""A view of points and curves in a vertical plane, for the review panel.

Two of them make the review: the profile along a span (horizontal axis:
metres along the line) and the cross-section (metres across it). The view
draws points, curves, marks and distances given as numpy arrays, zooms with
the wheel, moves with the mouse, and tells what the user points at. It
knows nothing of conductors.
"""
import math

import numpy as np
from qgis.PyQt.QtCore import QPointF, QRect, QRectF, Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor, QImage, QPainter, QPalette, QPen, QPolygonF
from qgis.PyQt.QtWidgets import QSizePolicy, QWidget

from ..utils.powerline_report import nice_step
from . import theme

LEFT, RIGHT, TOP, BOTTOM = 52, 10, 22, 24          # margins of the drawing, in pixels
LOOK, PICK, BOX = "look", "pick", "box"
STATION = "#1A73E8"                                 # the movable line and the box


def shown_colours(colours, paper):
    """Colours of the points (n, 3) as they are drawn on this paper: they are
    made for white, and are lighter on a dark one."""
    colours = np.asarray(colours, dtype=float).reshape(-1, 3)
    if theme.luminance(paper) <= 0.2:
        colours = 0.62 * colours + 0.38 * 255
    return colours.astype(np.uint8)


class Curve:
    """One line of the view. ``seen``: per vertex, whether points support it
    (the rest is dashed). ``band``: half height of its uncertainty."""

    def __init__(self, key, xy, colour, seen=None, width=1.6, band=None, bold=False, size=6.0):
        self.key, self.xy = key, np.asarray(xy, dtype=float)
        self.colour, self.seen, self.width, self.band, self.bold = colour, seen, width, band, bold
        self.size = size                            # of the circle, when the curve is one place


class SectionView(QWidget):
    clicked = pyqtSignal(float, float)              # look: a click; pick: a place
    hovered = pyqtSignal(float, float)
    boxed = pyqtSignal(float, float, float, float)  # a rectangle: x0, y0, x1, y1
    dragged = pyqtSignal(object, float, float)      # a handle was moved: key, x, y
    curve_clicked = pyqtSignal(object)              # the keys of the curves there, nearest first
    station_moved = pyqtSignal(float)

    def __init__(self, title, equal=False, unit="m", factor=1.0, parent=None, mirror=False):
        """``mirror``: x grows to the left (places across a line are positive
        on its left), and the axis is labelled growing to the right."""
        super().__init__(parent)
        self.mirror = mirror
        self.sides = ()                             # words at the left and right end of the axis
        self.title, self.equal, self.unit, self.factor = title, equal, unit, factor
        self.points, self.colours = np.empty((0, 2)), np.empty((0, 3), np.uint8)
        self.strong = np.empty(0, bool)             # points drawn larger
        self.curves, self.marks, self.links, self.handles, self.verticals = [], [], [], [], []
        self.station = None                         # position of the movable line
        self.base = 0.0                             # added to y in the labels of the axis
        self.range = [0.0, 1.0, 0.0, 1.0]           # x0, x1, y0, y1
        self.mode = LOOK
        self.empty_text = ""
        self._press = self._drag = self._box = self._image = None
        self._moved = False
        self.setMouseTracking(True)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    # -- content -----------------------------------------------------------
    def set_points(self, points, colours, strong=None):
        self.points = np.asarray(points, dtype=float).reshape(-1, 2)
        self.colours = np.asarray(colours, dtype=np.uint8).reshape(-1, 3)
        self.strong = np.zeros(len(self.points), bool) if strong is None else np.asarray(strong, bool)
        self._image = None
        self.update()

    def set_curves(self, curves):
        self.curves = list(curves)
        self.update()

    def set_overlays(self, marks=(), links=(), handles=(), verticals=()):
        """marks: (x, y, colour, text); links: (x0, y0, x1, y1, colour, text);
        handles: (key, x, y); verticals: (x, y0, y1, colour, text)."""
        self.marks, self.links = list(marks), list(links)
        self.handles, self.verticals = list(handles), list(verticals)
        self.update()

    def set_station(self, x):
        self.station = x
        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self._box = self._press = self._drag = None
        self.setCursor({LOOK: Qt.CursorShape.ArrowCursor, PICK: Qt.CursorShape.CrossCursor,
                        BOX: Qt.CursorShape.CrossCursor}[mode])
        self.update()

    def show_range(self, x0, x1, y0, y1, margin=0.05):
        width, height = max(x1 - x0, 0.5), max(y1 - y0, 0.5)
        self.range = [x0 - margin * width, x1 + margin * width, y0 - margin * height, y1 + margin * height]
        self._square()
        self._image = None
        self.update()

    def _square(self):
        """The same scale in both directions, when asked."""
        if not self.equal:
            return
        area = self.area()
        x0, x1, y0, y1 = self.range
        scale = max((x1 - x0) / max(area.width(), 1), (y1 - y0) / max(area.height(), 1))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        w, h = 0.5 * scale * area.width(), 0.5 * scale * area.height()
        self.range = [cx - w, cx + w, cy - h, cy + h]

    # -- places --------------------------------------------------------------
    def area(self):
        return QRect(LEFT, TOP, max(self.width() - LEFT - RIGHT, 10), max(self.height() - TOP - BOTTOM, 10))

    def to_pixel(self, x, y):
        area = self.area()
        x0, x1, y0, y1 = self.range
        share = (x - x0) / (x1 - x0)
        return (area.left() + (1.0 - share if self.mirror else share) * area.width(),
                area.top() + (y1 - y) / (y1 - y0) * area.height())

    def to_value(self, px, py):
        area = self.area()
        x0, x1, y0, y1 = self.range
        share = (px - area.left()) / area.width()
        return (x0 + (1.0 - share if self.mirror else share) * (x1 - x0),
                y1 - (py - area.top()) / area.height() * (y1 - y0))

    def scale(self):
        """Values per pixel, in x and in y."""
        area = self.area()
        return ((self.range[1] - self.range[0]) / area.width(), (self.range[3] - self.range[2]) / area.height())

    def nearest_point(self, x, y, pixels=9, among=None):
        """Index of the point nearest to a place within ``pixels``, or None.
        ``among``: a mask of the points to choose from."""
        if len(self.points) == 0:
            return None
        sx, sy = self.scale()
        d = np.hypot((self.points[:, 0] - x) / sx, (self.points[:, 1] - y) / sy)
        if among is not None:
            d = np.where(among, d, np.inf)
        i = int(np.argmin(d))
        return i if d[i] <= pixels else None

    def curves_at(self, x, y, pixels=7):
        """The curves under a place, nearest first (cables side by side lie
        on each other in a profile)."""
        sx, sy = self.scale()
        found = []
        for curve in self.curves:
            p = curve.xy / [sx, sy]
            q = np.array([x / sx, y / sy])
            if len(p) == 1:
                d = float(np.hypot(*(p[0] - q)))
            else:
                a, b = p[:-1], np.diff(p, axis=0)
                t = np.clip(((q - a) * b).sum(1) / np.maximum((b * b).sum(1), 1e-12), 0, 1)
                d = float(np.hypot(*(a + t[:, None] * b - q).T).min())
            if d <= pixels:
                found.append((d, curve.key))
        return [key for _d, key in sorted(found, key=lambda item: item[0])]

    # -- mouse -----------------------------------------------------------------
    @staticmethod
    def _place(event):
        p = event.position() if hasattr(event, "position") else event.pos()
        return float(p.x()), float(p.y())

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        px, py = self._place(event)
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        factor = 0.8 ** steps
        x, y = self.to_value(px, py)
        only_x = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier) and not self.equal
        only_y = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier) and not self.equal
        x0, x1, y0, y1 = self.range
        if not only_y:
            x0, x1 = x + (x0 - x) * factor, x + (x1 - x) * factor
        if not only_x:
            y0, y1 = y + (y0 - y) * factor, y + (y1 - y) * factor
        if x1 - x0 > 0.05 and y1 - y0 > 0.05 and x1 - x0 < 1e5 and y1 - y0 < 1e5:
            self.range = [x0, x1, y0, y1]
            self._image = None
            self.update()
        event.accept()

    def _handle_at(self, px, py, pixels=9):
        for key, x, y in self.handles:
            hx, hy = self.to_pixel(x, y)
            if math.hypot(px - hx, py - hy) <= pixels:
                return key
        return None

    def mousePressEvent(self, event):  # noqa: N802
        px, py = self._place(event)
        self._moved = False
        self._press = (px, py, list(self.range), event.button())
        if event.button() == Qt.MouseButton.LeftButton:
            if self.mode == BOX:
                self._box = [px, py, px, py]
            elif self.mode == LOOK:
                handle = self._handle_at(px, py)
                if handle is not None:
                    self._drag = ("handle", handle)
                elif self.station is not None and abs(px - self.to_pixel(self.station, 0)[0]) <= 5:
                    self._drag = ("station", None)
        self.setFocus()

    def mouseMoveEvent(self, event):  # noqa: N802
        px, py = self._place(event)
        x, y = self.to_value(px, py)
        self.hovered.emit(x, y)
        if self._press is None:
            near = self.mode == LOOK and (self._handle_at(px, py) is not None or (
                self.station is not None and abs(px - self.to_pixel(self.station, 0)[0]) <= 5))
            if self.mode == LOOK:
                self.setCursor(Qt.CursorShape.SizeAllCursor if near else Qt.CursorShape.ArrowCursor)
            return
        if math.hypot(px - self._press[0], py - self._press[1]) > 3:
            self._moved = True
        if not self._moved:
            return
        if self._box is not None:
            self._box[2:] = [px, py]
            self.update()
        elif self._drag is not None and self._drag[0] == "handle":
            self.handles = [(key, x, y) if key == self._drag[1] else (key, hx, hy) for key, hx, hy in self.handles]
            self.update()
        elif self._drag is not None:
            self.station_moved.emit(x)
        else:
            sx, sy = self.scale()
            dx, dy = (px - self._press[0]) * (-sx if self.mirror else sx), (py - self._press[1]) * sy
            x0, x1, y0, y1 = self._press[2]
            self.range = [x0 - dx, x1 - dx, y0 + dy, y1 + dy]
            self._image = None
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802
        px, py = self._place(event)
        press, box, drag, moved = self._press, self._box, self._drag, self._moved
        self._press = self._box = self._drag = None
        self.update()
        if press is None or event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = self.to_value(px, py)
        if box is not None:
            if moved:
                a, b = self.to_value(box[0], box[1]), self.to_value(px, py)
                self.boxed.emit(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
            return
        if drag is not None:
            if drag[0] == "handle" and moved:
                self.dragged.emit(drag[1], x, y)
            return
        if moved:
            return
        if self.mode == LOOK:
            keys = self.curves_at(x, y)
            if keys:
                self.curve_clicked.emit(keys)
                return
        self.clicked.emit(x, y)

    def resizeEvent(self, event):  # noqa: N802
        self._square()
        self._image = None
        super().resizeEvent(event)

    # -- drawing -----------------------------------------------------------------
    def _points_image(self, paper):
        """The points as a picture: a few milliseconds for a million of them."""
        area = self.area()
        ratio = float(self.devicePixelRatioF())
        width, height = max(int(area.width() * ratio), 1), max(int(area.height() * ratio), 1)
        image = np.empty((height, width, 4), np.uint8)
        image[:] = (paper.blue(), paper.green(), paper.red(), 255)
        if len(self.points):
            x0, x1, y0, y1 = self.range
            share = (self.points[:, 0] - x0) / (x1 - x0)
            px = ((1.0 - share if self.mirror else share) * width).astype(np.int64)
            py = ((y1 - self.points[:, 1]) / (y1 - y0) * height).astype(np.int64)
            size = max(int(round(ratio)), 1) if len(self.points) > 60000 else max(int(round(1.6 * ratio)), 2)
            shown = shown_colours(self.colours, paper)
            for strong in (False, True):
                own = self.strong == strong
                side = size + (1 if strong else 0)
                ox, oy, colour = px[own], py[own], shown[own][:, ::-1]
                for i in range(side):
                    for j in range(side):
                        x, y = ox + i, oy + j
                        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                        image[y[inside], x[inside], :3] = colour[inside]
        picture = QImage(image.data, width, height, 4 * width, QImage.Format.Format_RGB32).copy()
        picture.setDevicePixelRatio(ratio)
        return picture

    def _polyline(self, painter, xy, pen):
        painter.setPen(pen)
        painter.drawPolyline(QPolygonF([QPointF(*self.to_pixel(x, y)) for x, y in xy]))

    def _colours_of_theme(self):
        """(ink, paper of the drawing, colour around it), all opaque. A QGIS
        theme with a style sheet leaves the palette without a background."""
        ink, frame = theme.surface()
        paper = self.palette().color(QPalette.ColorRole.Base)
        if paper.alpha() < 255 or theme.contrast(ink, paper) < 4.5:
            paper = QColor(frame)
        for colour in (ink, paper, frame):
            colour.setAlpha(255)
        return ink, paper, frame

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        ink, paper, frame = self._colours_of_theme()
        self._ink, self._paper = ink, paper
        painter.fillRect(self.rect(), frame)
        area = self.area()
        if self._image is None or self._image[1] != paper.rgb():
            self._image = (self._points_image(paper), paper.rgb())
        painter.drawImage(area.topLeft(), self._image[0])
        self._grid(painter, area, ink)
        painter.setClipRect(area)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for x, y0, y1, colour, text in self.verticals:
            top, bottom = self.to_pixel(x, y1), self.to_pixel(x, y0)
            painter.setPen(QPen(self._shade(colour), 2.0))
            painter.drawLine(QPointF(*top), QPointF(*bottom))
            if text:
                self._label(painter, top[0] + 4, max(top[1] - 4, area.top() + 12), text)
        for x0, y0, x1, y1, colour, text in self.links:
            a, b = self.to_pixel(x0, y0), self.to_pixel(x1, y1)
            painter.setPen(QPen(self._shade(colour), 2.0))
            painter.drawLine(QPointF(*a), QPointF(*b))
            if text:
                self._label(painter, 0.5 * (a[0] + b[0]) + 6, 0.5 * (a[1] + b[1]), text)
        for curve in self.curves:
            self._curve(painter, curve)
        if self.station is not None:
            px = self.to_pixel(self.station, 0)[0]
            painter.setPen(QPen(self._shade(STATION), 1.6))
            painter.drawLine(QPointF(px, area.top()), QPointF(px, area.bottom()))
        for x, y, colour, text in self.marks:
            p = QPointF(*self.to_pixel(x, y))
            painter.setPen(QPen(self._shade(colour), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(p, 5.0, 5.0)
            if text:
                self._label(painter, p.x() + 8, p.y() - 6, text)
        painter.setBrush(QColor(paper))
        for _key, x, y in self.handles:
            p = QPointF(*self.to_pixel(x, y))
            painter.setPen(QPen(ink, 1.8))
            painter.drawRect(QRectF(p.x() - 4.5, p.y() - 4.5, 9, 9))
        if self._box is not None:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self._shade(STATION), 1.2, Qt.PenStyle.DashLine))
            x0, y0, x1, y1 = self._box
            painter.drawRect(QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)))
        painter.setClipping(False)
        painter.setPen(ink)
        painter.drawText(QRect(LEFT, 2, area.width(), TOP - 4),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), self.title)
        for text, x in zip(self.sides, (area.left() + 6, area.right() + 1)):
            self._label(painter, x, area.top() + 16, text)
        if self.empty_text:
            painter.drawText(area, int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), self.empty_text)
        painter.end()

    def _label(self, painter, x, y, text):
        """Words on the drawing, inside its frame and on paper of their own:
        points must not run through them."""
        area, box = self.area(), painter.fontMetrics().boundingRect(text)
        x = min(max(x, area.left() + 3), area.right() - box.width() - 5)
        y = min(max(y, area.top() + box.height()), area.bottom() - 4)
        paper = QColor(self._paper)
        paper.setAlpha(205)
        painter.fillRect(QRectF(x - 2, y + box.top(), box.width() + 6, box.height()), paper)
        painter.drawText(QPointF(x, y), text)

    def _shade(self, colour):
        """A colour as it can be seen on the paper of the theme."""
        return theme.tone(colour, self._ink, self._paper, 3.0)

    def _curve(self, painter, curve):
        if len(curve.xy) == 0:
            return
        colour = self._shade(curve.colour) if curve.colour else QColor(self._ink)
        if len(curve.xy) == 1:                       # a conductor cut by the section
            p = QPointF(*self.to_pixel(*curve.xy[0]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(colour, 3.0 if curve.bold else curve.width))
            painter.drawEllipse(p, curve.size, curve.size)
            return
        if curve.band is not None and np.isfinite(curve.band).all():
            up = curve.xy + np.column_stack([np.zeros(len(curve.xy)), curve.band])
            down = curve.xy - np.column_stack([np.zeros(len(curve.xy)), curve.band])
            shade = QColor(colour)
            shade.setAlpha(50)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shade)
            painter.drawPolygon(QPolygonF([QPointF(*self.to_pixel(x, y)) for x, y in np.vstack([up, down[::-1]])]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        width = curve.width + (1.4 if curve.bold else 0.0)
        seen = np.ones(len(curve.xy), bool) if curve.seen is None else np.asarray(curve.seen, bool)
        edges = np.flatnonzero(np.diff(seen.astype(int))) + 1
        for part in np.split(np.arange(len(seen)), edges):
            index = np.arange(max(part[0] - 1, 0), part[-1] + 1)
            pen = QPen(colour, width)
            if not seen[part[0]]:
                pen.setStyle(Qt.PenStyle.DashLine)
            self._polyline(painter, curve.xy[index], pen)

    def _grid(self, painter, area, ink):
        faint = QColor(ink)
        faint.setAlpha(36)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        x0, x1 = (value * self.factor for value in self.range[:2])
        y0, y1 = ((value + self.base) * self.factor for value in self.range[2:])
        if self.mirror:
            x0, x1 = -x1, -x0
        way = -1.0 if self.mirror else 1.0
        for low, high, pixels, flat in ((x0, x1, area.width(), True), (y0, y1, area.height(), False)):
            step = nice_step(high - low, pixels, 80 if flat else 45)
            digits = max(0, -int(math.floor(math.log10(step) + 1e-9)))
            value = math.ceil(low / step) * step
            while value <= high + 1e-9:
                if flat:
                    p = int(self.to_pixel(way * value / self.factor, 0)[0])
                    painter.setPen(faint)
                    painter.drawLine(p, area.top(), p, area.bottom())
                    painter.setPen(ink)
                    painter.drawText(QRect(p - 40, area.bottom() + 3, 80, BOTTOM - 4),
                                     int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                                     f"{value + 0.0:.{digits}f}")
                else:
                    p = int(self.to_pixel(0, value / self.factor - self.base)[1])
                    painter.setPen(faint)
                    painter.drawLine(area.left(), p, area.right(), p)
                    painter.setPen(ink)
                    painter.drawText(QRect(0, p - 9, LEFT - 5, 18),
                                     int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                                     f"{value + 0.0:.{digits}f}")
                value += step
        faint.setAlpha(110)
        painter.setPen(faint)
        painter.drawRect(area)
