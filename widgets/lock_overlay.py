"""Lock screen of a classifier the free plugin does not run.

When the classifier on screen has an ``access`` text (core/registry.py) the
panel keeps its controls where they are, greyed out, and this overlay covers
them with a translucent veil: a padlock, the classifier's name, one line
saying what unlocks the model, then two numbered steps: "1. Buy a licence"
opens the checkout of that licence in the browser, and "2. Enter your key"
opens the licence window. Nothing opens by
itself and the screen cannot be dismissed: it is the run gate of that
classifier, so the "hide Cohort invitation" setting of the cohort card has
nothing to do with it.

The screen is drawn in two colours, an ink and a paper, both taken from one
place (``gui.theme.card_colours``: the ink of the plugin's icons for the
theme, and the paper it is readable on). The card is the paper; the text,
the padlock (a thin outline), the button (a plain block of ink with its
text in paper) and the link are the ink; the veil is the paper let through.
Nothing is read from the palette or left to the style sheet of a QGIS UI
theme: under such a theme the palette no longer says what the background
of a panel is, and a colour of the palette next to a colour of the theme
gave dark text on a dark card. The colours are taken again when the theme
changes while QGIS runs.

``LockNotice`` is the card (also shown in a dialog when the classification
environment is not installed yet); ``LockOverlay`` is the veil that carries
it over a panel.
"""
from qgis.PyQt.QtCore import QEvent, QPointF, QRectF, QSize, QUrl, Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor, QDesktopServices, QPainter, QPainterPath, QPen
from qgis.PyQt.QtWidgets import QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

_VEIL = 0.74          # opacity of the veil over the greyed-out controls
_CARD_MARGIN = 18     # space between the notice and the edge of its card
_NOTICE_WIDTH = 300
_CARD_WIDTH = 270     # the card as it is offered to its layout
_OVERLAY_MARGIN = 24  # space kept between the card and the edges of the panel
_OVERLAY_MIN_MARGIN = 4  # what is left of it in a panel too narrow for the card
_THEME_EVENTS = tuple(
    getattr(QEvent.Type, name) for name in
    ("PaletteChange", "ApplicationPaletteChange", "StyleChange", "ThemeChange")
    if hasattr(QEvent.Type, name)
)


def _notice_style(ink: str, paper: str) -> str:
    """Style of the notice in its two colours. Monochrome: the button is a
    block of ink with its text in paper, outlined when hovered or pressed."""
    return (
        f"QWidget#lockNotice QLabel {{ color: {ink}; background: transparent; }}"
        f"QPushButton#lockEnrol {{ background: {ink}; color: {paper};"
        f" border: 1px solid {ink}; border-radius: 6px; padding: 7px 22px; }}"
        f"QPushButton#lockEnrol:hover {{ background: transparent; color: {ink}; }}"
        f"QPushButton#lockEnrol:pressed {{ background: transparent; color: {ink}; }}"
        f"QPushButton#lockKey {{ background: transparent; color: {ink};"
        f" border: 1px solid {ink}; border-radius: 6px; padding: 7px 22px; }}"
        f"QPushButton#lockKey:hover {{ background: {ink}; color: {paper}; }}"
        f"QPushButton#lockKey:pressed {{ background: {ink}; color: {paper}; }}"
    )


def _device_line(found, info) -> str:
    """What a model for NVIDIA GPUs needs, and what this computer has
    (``found`` None: not known yet)."""
    if found is None:
        return "This model needs an NVIDIA GPU."
    if not found:
        return ("This model needs an NVIDIA GPU, and none was found on this computer: "
                "it would not run here.")
    return f"This model needs an NVIDIA GPU. Found here: {info.get('name') or 'an NVIDIA GPU'}."


def access_url(classifier):
    """The page that presents the licence of ``classifier``, as it is opened:
    the plain address, without any tag or identifier."""
    from ..core import licence_config
    return licence_config.purchase_url(classifier.id) or classifier.access_url


def open_access_page(classifier):
    url = access_url(classifier)
    return bool(url) and QDesktopServices.openUrl(QUrl(url))


class _Padlock(QWidget):
    """A padlock drawn as a thin outline in ``colour`` (the ink of the notice)."""

    def __init__(self, size=44, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.colour = QColor(0, 0, 0)

    def paintEvent(self, _event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            unit = self.width() / 44.0
            painter.scale(unit, unit)
            pen = QPen(QColor(self.colour), 2.0)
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


class LockNotice(QWidget):
    """The card: padlock, name, one line and the button; ``set_classifier``
    fills it. ``key_requested`` is emitted by "2. Enter your key".
    ``ink`` and ``paper`` are its two colours (see ``refresh_colours``)."""

    key_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._classifier = None
        self._probe = None
        self.setObjectName("lockNotice")
        self.ink = QColor(0, 0, 0)
        self.paper = QColor(255, 255, 255)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(_CARD_MARGIN, _CARD_MARGIN, _CARD_MARGIN, _CARD_MARGIN)
        layout.setSpacing(8)

        self.padlock = _Padlock(parent=self)
        layout.addWidget(self.padlock, 0, Qt.AlignmentFlag.AlignHCenter)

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

        # What the model needs and whether this computer has it, before anybody buys.
        self.device = QLabel("")
        self.device.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.device.setWordWrap(True)
        self.device.hide()
        layout.addWidget(self.device)

        layout.addSpacing(6)
        self.button = QPushButton("")
        self.button.setObjectName("lockEnrol")
        self.button.setAutoDefault(False)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self._open)
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignHCenter)

        # Step 2, shown only when this build knows a licence service: a button
        # as plain as step 1, so that a buyer coming back sees where the key goes.
        self.key_button = QPushButton("")
        self.key_button.setObjectName("lockKey")
        self.key_button.setAutoDefault(False)
        self.key_button.setToolTip(
            "Already bought a licence? Enter its key here to unlock the model on "
            "this computer.")
        self.key_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_button.clicked.connect(self.key_requested)
        layout.addWidget(self.key_button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.key_button.hide()

        self.setMaximumWidth(_NOTICE_WIDTH + 2 * _CARD_MARGIN)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.refresh_colours()
        # Again once a theme change is over: its style and palette events come
        # one after the other, and the first may arrive before the new palette.
        from ..gui import theme
        theme.on_change(self.refresh_colours)

    def refresh_colours(self) -> bool:
        """Take the two colours of the notice again (the theme may have
        changed) and draw everything in them. Returns True when they changed."""
        from ..gui import theme
        ink, paper = theme.card_colours()
        style = _notice_style(ink.name(), paper.name())
        changed = (ink, paper) != (self.ink, self.paper) or self.styleSheet() != style
        self.ink, self.paper = ink, paper
        self.padlock.colour = QColor(ink)
        if self.styleSheet() != style:
            self.setStyleSheet(style)
        if changed:
            self.padlock.update()
            self.update()
            if self.parentWidget() is not None:
                self.parentWidget().update()     # the veil is in the same paper
        return changed

    def changeEvent(self, event):  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() in _THEME_EVENTS:
            self.refresh_colours()

    def sizeHint(self):  # noqa: N802 - Qt API
        """The card at its width, as tall as its wrapped lines need there (a
        layout that centres the card asks for this size, not for a height at
        the width it gives)."""
        width = min(self.maximumWidth(), _CARD_WIDTH)
        return QSize(width, self.layout().totalHeightForWidth(width))

    def minimumSizeHint(self):  # noqa: N802 - Qt API
        return self.sizeHint()

    def paintEvent(self, _event):  # noqa: N802 - Qt API
        """The card: a plain block of paper under the notice, with a hairline of ink."""
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            border = QColor(self.ink)
            border.setAlphaF(0.14)
            painter.setPen(QPen(border, 1.0))
            painter.setBrush(QColor(self.paper))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12.0, 12.0)
        finally:
            painter.end()

    def set_classifier(self, classifier):
        self._classifier = classifier
        self.refresh_colours()
        if classifier is None:
            return
        from ..core import licence_config
        self.title.setText(classifier.display_name)
        self._show_device(classifier)
        has_key = licence_config.available()
        self.key_button.setVisible(has_key)
        self.key_button.setText(licence_config.KEY_BUTTON)
        if getattr(classifier, "licensed_without_model", False):
            # The key covers it, but this version of the plugin has no model yet.
            self.text.setText("Included in your licence. The model arrives with a coming "
                              "version of the plugin.")
            self.text.setToolTip("")
            self.button.hide()
            self._same_width()
            return
        self.text.setText(classifier.access_line)
        self.text.setToolTip(classifier.access)
        page = access_url(classifier)
        self.button.setVisible(bool(page))
        # Two steps when both are offered: 1. Buy a licence, 2. Enter your key.
        steps = bool(page) and has_key
        self.button.setText(("1. " if steps else "") + classifier.access_button + " ↗")
        if steps:
            self.key_button.setText("2. " + licence_config.KEY_BUTTON)
        self.button.setToolTip(
            "Opens the checkout of this licence in your browser: what it includes, its "
            f"terms and its price. Your key is shown after the payment.\n{page}")
        self._same_width()

    def _show_device(self, classifier):
        """The line about the GPU: from what is known already, and again when
        the driver has answered (asked away from the QGIS window: it can take
        seconds)."""
        primary = getattr(classifier, "primary", None)
        needs_gpu = primary is not None and not primary.supports_device("cpu")
        self.device.setVisible(needs_gpu)
        if not needs_gpu:
            return
        from ..utils import venv_manager
        known = venv_manager._gpu_detect_cache
        self.device.setText(_device_line(*(known or (None, {}))))
        if known is None and self._probe is None:
            from ..dialogs.deps_install_dialog import _GpuProbe
            from ..utils.thread_lifetime import retain_thread
            self._probe = retain_thread(_GpuProbe())
            self._probe.detected.connect(self._gpu_answered)
            self._probe.start()

    def _gpu_answered(self, found, info):
        self._probe = None
        self.device.setText(_device_line(bool(found), info))
        self.updateGeometry()
        if isinstance(self.parentWidget(), LockOverlay):
            self.parentWidget()._place()        # the card is as tall as its lines need

    def buttons_width(self) -> int:
        """The width the shown step buttons need, borders included."""
        shown = [b for b in (self.button, self.key_button) if not b.isHidden()]
        return max((max(b.minimumWidth(), b.sizeHint().width()) for b in shown), default=0)

    def _same_width(self):
        """The two step buttons as wide as each other, one above the other.
        Called again each time the card is placed (a font or style change
        while the lock screen is shown changes their natural width); it only
        changes a minimum width that differs, so placing never loops."""
        shown = [b for b in (self.button, self.key_button) if not b.isHidden()]
        width = max(b.sizeHint().width() for b in shown) if len(shown) == 2 else 0
        for button in (self.button, self.key_button):
            wanted = width if button in shown else 0
            if button.minimumWidth() != wanted:
                button.setMinimumWidth(wanted)

    def _open(self):
        if self._classifier is not None:
            open_access_page(self._classifier)


class LockOverlay(QWidget):
    """Veil over ``host`` from the bottom of ``below`` down, with the notice."""

    def __init__(self, host, below=None):
        super().__init__(host)
        self._host = host
        self._below = below
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        # Placed by hand (_place): centred, a little above the middle, at the
        # size its lines need with the fonts of the theme.
        self.notice = LockNotice(parent=self)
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
        self._place()                       # again with the fonts the theme gives once shown

    def _place(self):
        top = 0
        if self._below is not None and not self._below.isHidden():
            top = self._below.geometry().bottom() + 1
        self.setGeometry(0, top, self._host.width(), max(0, self._host.height() - top))
        self.notice.ensurePolished()
        self.notice._same_width()
        size = self.notice.sizeHint()
        # The card is never narrower than its step buttons and its own margins:
        # in a narrow panel it takes some of the space kept around it instead,
        # so that no button is cut (fonts and styles differ between QGIS 3 and 4).
        need = self.notice.buttons_width() + 2 * _CARD_MARGIN
        self.notice.setMaximumWidth(max(_NOTICE_WIDTH + 2 * _CARD_MARGIN, need))
        side = _OVERLAY_MARGIN
        if self.width() - 2 * side < need:
            side = max(_OVERLAY_MIN_MARGIN, (self.width() - need) // 2)
        width = min(max(size.width(), need), max(0, self.width() - 2 * side))
        height = self.notice.layout().totalHeightForWidth(width)
        free = max(0, self.height() - 2 * _OVERLAY_MARGIN - height)
        self.notice.setGeometry((self.width() - width) // 2, _OVERLAY_MARGIN + free * 2 // 5,
                                width, height)

    def eventFilter(self, _watched, event):  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show,
                            QEvent.Type.LayoutRequest) and not self.isHidden():
            self._place()
            self.raise_()
        return False

    def paintEvent(self, _event):  # noqa: N802 - Qt API
        """The veil: the paper of the notice, let through over the controls.
        The notice draws its own card."""
        painter = QPainter(self)
        try:
            veil = QColor(self.notice.paper)
            veil.setAlphaF(_VEIL)
            painter.fillRect(self.rect(), veil)
        finally:
            painter.end()

    def refresh_colours(self) -> bool:
        """The theme changed: the notice and the veil take their colours again
        (and the card its size: a theme may change the fonts)."""
        changed = self.notice.refresh_colours()
        if not self.isHidden():
            self._place()
        self.update()
        return changed

    # Clicks on the veil stop here: nothing under it reacts.
    def mousePressEvent(self, event):  # noqa: N802 - Qt API
        event.accept()

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt API
        event.accept()

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt API
        event.accept()

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        event.accept()
