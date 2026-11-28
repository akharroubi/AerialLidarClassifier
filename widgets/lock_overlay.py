"""Lock screen of a classifier the free plugin does not run.

When the classifier on screen has an ``access`` text (core/registry.py) the
panel keeps its controls where they are, greyed out, and this overlay covers
them with a translucent veil: a padlock, the classifier's name, one line
saying who gets the model, and one button that opens the Cohort page in the
browser. The screen has no colour of its own: the padlock is a thin outline
and the button a plain block, both in the text colour of the theme. Nothing opens by itself and the screen cannot be dismissed: it is
the run gate of that classifier, so the "hide Cohort invitation" setting of
the cohort card does not apply to it.

``LockNotice`` is the content alone (also shown in a dialog when the
classification environment is not installed yet); ``LockOverlay`` is the
veil that carries it over a panel.
"""
from urllib.parse import urlencode

from qgis.PyQt.QtCore import QEvent, QPointF, QRectF, QUrl, Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor, QDesktopServices, QPainter, QPainterPath, QPen
from qgis.PyQt.QtWidgets import QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

_VEIL = 0.74          # opacity of the veil over the greyed-out controls
_CARD_MARGIN = 18     # space between the notice and the edge of its card
_NOTICE_WIDTH = 300
# Monochrome: a block in the text colour of the theme, outlined when hovered.
_BUTTON_STYLE = (
    "QPushButton#lockEnrol { background: palette(text); color: palette(window);"
    " border: 1px solid palette(text); border-radius: 6px; padding: 7px 22px; }"
    "QPushButton#lockEnrol:hover { background: transparent; color: palette(text); }"
    "QPushButton#lockEnrol:pressed { background: transparent; color: palette(text); }"
)


def access_url(classifier):
    """The classifier's access page with constant campaign tags (no identifiers)."""
    return classifier.access_url + "?" + urlencode({
        "utm_source": "aerial_lidar_classifier", "utm_medium": "plugin",
        "utm_campaign": "qgis3d", "utm_content": f"access_{classifier.id}",
    })


def open_access_page(classifier):
    return QDesktopServices.openUrl(QUrl(access_url(classifier)))


class _Padlock(QWidget):
    """A padlock drawn as a thin outline in the text colour of the theme."""

    def __init__(self, size=44, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, _event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            unit = self.width() / 44.0
            painter.scale(unit, unit)
            pen = QPen(self.palette().text().color(), 2.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(10.0, 20.0, 24.0, 18.0), 4.0, 4.0)
            shackle = QPainterPath()
            shackle.moveTo(15.0, 20.0)
            shackle.lineTo(15.0, 14.5)
            shackle.arcTo(QRectF(15.0, 7.5, 14.0, 14.0), 180.0, -180.0)
            shackle.lineTo(29.0, 20.0)
            painter.drawPath(shackle)
            painter.drawLine(QPointF(22.0, 27.5), QPointF(22.0, 31.0))
        finally:
            painter.end()


_LINK_STYLE = (
    "QPushButton#lockKey { background: transparent; border: none; color: palette(text);"
    " text-decoration: underline; padding: 2px 6px; }"
)


class LockNotice(QWidget):
    """Padlock, name, one line and the button; ``set_classifier`` fills it.
    ``key_requested`` is emitted by "I have a licence key"."""

    key_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._classifier = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(_Padlock(parent=self), 0, Qt.AlignmentFlag.AlignHCenter)

        self.title = QLabel("")
        self.title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.title.setWordWrap(True)
        font = self.title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() + 2.0)
        self.title.setFont(font)
        layout.addWidget(self.title)

        self.text = QLabel("")
        self.text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.text.setWordWrap(True)
        layout.addWidget(self.text)

        layout.addSpacing(6)
        self.button = QPushButton("")
        self.button.setObjectName("lockEnrol")
        self.button.setStyleSheet(_BUTTON_STYLE)
        self.button.setAutoDefault(False)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self._open)
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignHCenter)

        # Shown only when this build knows a licence service.
        self.key_button = QPushButton("I have a licence key")
        self.key_button.setObjectName("lockKey")
        self.key_button.setStyleSheet(_LINK_STYLE)
        self.key_button.setFlat(True)
        self.key_button.setAutoDefault(False)
        self.key_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_button.clicked.connect(self.key_requested)
        layout.addWidget(self.key_button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.key_button.hide()

        self.setMaximumWidth(_NOTICE_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

    def set_classifier(self, classifier):
        self._classifier = classifier
        if classifier is None:
            return
        from ..core import licence_config
        self.title.setText(classifier.display_name)
        self.key_button.setVisible(licence_config.available())
        if getattr(classifier, "licensed_without_model", False):
            # The key covers it, but this version of the plugin has no model yet.
            self.text.setText("Included in your licence. The model arrives with a coming "
                              "version of the plugin.")
            self.text.setToolTip("")
            self.button.hide()
            return
        self.button.show()
        self.text.setText(classifier.access_line)
        self.text.setToolTip(classifier.access)
        if licence_config.available() and licence_config.PURCHASE_URL:
            self.button.setText(licence_config.PURCHASE_BUTTON + " ↗")
            self.button.setToolTip(f"Opens {licence_config.PURCHASE_URL} in your browser.")
        else:
            self.button.setText(classifier.access_button + " ↗")
            self.button.setToolTip(f"Opens {classifier.access_url} in your browser.")

    def _open(self):
        from ..core import licence_config
        if self._classifier is None:
            return
        if licence_config.available() and licence_config.PURCHASE_URL:
            QDesktopServices.openUrl(QUrl(licence_config.PURCHASE_URL))
        else:
            open_access_page(self._classifier)


class LockOverlay(QWidget):
    """Veil over ``host`` from the bottom of ``below`` down, with the notice."""

    def __init__(self, host, below=None):
        super().__init__(host)
        self._host = host
        self._below = below
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addStretch(2)
        self.notice = LockNotice(parent=self)
        layout.addWidget(self.notice, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(3)
        host.installEventFilter(self)
        if below is not None:
            below.installEventFilter(self)
        self.hide()

    # The tests and the panel read the notice through the overlay.
    @property
    def title(self):
        return self.notice.title

    @property
    def text(self):
        return self.notice.text

    @property
    def button(self):
        return self.notice.button

    @property
    def key_button(self):
        return self.notice.key_button

    def set_classifier(self, classifier):
        """Show the lock screen of ``classifier``; hide it when it is not locked."""
        if classifier is None or not classifier.locked:
            self.hide()
            return
        self.notice.set_classifier(classifier)
        self._place()
        self.show()
        self.raise_()

    def _place(self):
        top = 0
        if self._below is not None and not self._below.isHidden():
            top = self._below.geometry().bottom() + 1
        self.setGeometry(0, top, self._host.width(), max(0, self._host.height() - top))

    def eventFilter(self, _watched, event):  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show,
                            QEvent.Type.LayoutRequest) and not self.isHidden():
            self._place()
            self.raise_()
        return False

    def paintEvent(self, _event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            veil = QColor(self.palette().window().color())
            veil.setAlphaF(_VEIL)
            painter.fillRect(self.rect(), veil)
            # A plain card behind the notice keeps its text readable.
            card = QRectF(self.notice.geometry()).adjusted(
                -_CARD_MARGIN, -_CARD_MARGIN, _CARD_MARGIN, _CARD_MARGIN)
            fill = QColor(self.palette().base().color())
            fill.setAlphaF(0.96)
            border = QColor(self.palette().text().color())
            border.setAlphaF(0.14)
            painter.setPen(QPen(border, 1.0))
            painter.setBrush(fill)
            painter.drawRoundedRect(card, 12.0, 12.0)
        finally:
            painter.end()

    # Clicks on the veil stop here: nothing under it reacts.
    def mousePressEvent(self, event):  # noqa: N802 - Qt API
        event.accept()

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt API
        event.accept()

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt API
        event.accept()

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        event.accept()
