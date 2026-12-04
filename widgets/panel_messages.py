"""Messages of a panel that are never cut off: they wrap.

A panel can be as narrow as 360 pixels. Two things cut a message there.

The message bar of QGIS shows the text of a message in a field one line
high, with small arrows to scroll through the rest. Across the main window
that line is long enough; in a panel a sentence does not fit and its end is
out of sight. ``PanelMessageBar`` is the message bar of QGIS with messages
whose text is laid out over as many lines as the width of the panel asks
for (``WrappedMessage``); the bar takes the height of the text. Everything
else is QGIS's own: the icon and the colours of each level, the countdown,
the close button, the list of the messages still to read, and the copy of
every message in the Messages tab of the log.

A label that wraps does so between words only. A status line that names a
file or a folder holds a word longer than the line: the label then asks for
the width of that word, which widens the panel or, where the panel cannot
follow, cuts the line. ``WrappedText`` is the text of both: it takes the
width it is given, breaks a word that is longer than a line where the line
ends, and asks for the height that gives.
"""
from qgis.core import Qgis
from qgis.gui import QgsMessageBar, QgsMessageBarItem
from qgis.PyQt.QtCore import QSize, Qt
from qgis.PyQt.QtGui import QTextOption
from qgis.PyQt.QtWidgets import QFrame, QSizePolicy, QTextBrowser, QTextEdit

_WRAP = QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
# The text lies on whatever is under it: no field is drawn around it, also
# under a QGIS UI theme, whose style gives every text field a background, a
# border and a padding.
_ON_THE_PANEL = " background: transparent; border: none; padding: 0px;"


class WrappedText(QTextBrowser):
    """Text that takes the width it is given and the height that width asks
    for, with the look of a label: no frame, no background, no scroll bar.

    ``plain``: the text is never read as rich text (an error message, a
    file name). ``selectable``: it can be selected and copied, and a link in
    it opens in the browser; otherwise it is as inert as a label.
    ``text()`` is the text it was given."""

    def __init__(self, text: str = "", parent=None, plain: bool = False, selectable: bool = True):
        super().__init__(parent)
        self._given = ""
        self._plain = bool(plain)
        self.setObjectName("wrappedMessage")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setReadOnly(True)
        self.setOpenExternalLinks(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrapMode(_WRAP)
        self.document().setDocumentMargin(0)
        self._style = ""
        self.setStyleSheet("")
        self.viewport().setAutoFillBackground(False)
        if selectable:
            self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        else:
            self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
            self.viewport().unsetCursor()
        # A copy of the text, laid out apart from what is on screen to answer
        # "how high at this width" (made by setText).
        self._measure = None
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setText(text)

    def text(self) -> str:
        return self._given

    def wordWrap(self) -> bool:  # noqa: N802 - as QLabel
        return True

    def styleSheet(self) -> str:  # noqa: N802 - Qt API
        return self._style

    def setStyleSheet(self, style):  # noqa: N802 - Qt API
        """``style``: declarations without a selector ("color: #c62828;"),
        as for a label. The look of a label is kept whatever it says."""
        self._style = str(style or "")
        super().setStyleSheet(f"{self._style}{_ON_THE_PANEL}".strip())

    def setText(self, text):  # noqa: N802 - Qt API
        self._given = str(text)
        if self._plain:
            self.setPlainText(self._given)
        else:
            super().setText(self._given)        # rich text when it looks like it, as in a label
        if self._measure is not None:
            self._measure.deleteLater()
        self._measure = self.document().clone(self)
        self._measure.setDocumentMargin(0)
        option = QTextOption(self._measure.defaultTextOption())
        option.setWrapMode(_WRAP)
        self._measure.setDefaultTextOption(option)
        self.updateGeometry()

    def _around(self) -> int:
        margins = self.contentsMargins()
        return margins.top() + margins.bottom() + 2 * self.frameWidth()

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        if not self._given or self._measure is None:
            return 0                    # as an empty label: no line at all
        margins = self.contentsMargins()
        inner = max(1, width - margins.left() - margins.right() - 2 * self.frameWidth())
        self._measure.setDefaultFont(self.font())
        self._measure.setTextWidth(inner)
        return int(self._measure.size().height() + 0.999) + self._around()

    def _one_line(self) -> int:
        return self.fontMetrics().lineSpacing() + self._around() if self._given else 0

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        """One line: the width is whatever the panel has, never asked for."""
        return QSize(120, self._one_line())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(40, self._one_line())

    def changeEvent(self, event):  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == event.Type.FontChange:
            self.updateGeometry()

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        """Left to the panel: it scrolls what the text lies on (and the
        wheel with Ctrl does not change the size of the letters)."""
        event.ignore()


class WrappedMessage(QgsMessageBarItem):
    """A message of the bar whose text wraps (``body`` is the text shown).

    The item still carries its text for QGIS (``text()``, and the copy QGIS
    writes in the Messages tab of the log); the one-line field QGIS builds
    for it is hidden and ``body`` is shown in its place."""

    def __init__(self, text: str, level=Qgis.MessageLevel.Info, duration: int = 0, parent=None):
        self.body = WrappedText(text)
        super().__init__("", text, self.body, level, duration, parent)
        # The icon keeps its size and the text takes the rest of the width.
        self.layout().setStretchFactor(self.body, 1)
        self._hide_the_line()

    def _hide_the_line(self):
        for field in self.findChildren(QTextEdit):
            if field is not self.body:
                field.hide()

    def setText(self, text):  # noqa: N802 - QGIS API
        super().setText(text)
        self.body.setText(text)
        self._hide_the_line()
        return self


class PanelMessageBar(QgsMessageBar):
    """QgsMessageBar for a panel: ``pushMessage(text, level, duration)`` and
    ``createMessage(text)`` give messages that wrap."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # As wide as the panel, never asking it to be wider. As high as the
        # text at that width, which the layout of the panel asks for
        # (height for width); "Maximum" lets the panel keep its own minimum
        # height, where "Fixed" would add to it the height of the text at
        # the narrowest width a message bar can have.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)

    def createMessage(self, text, parent=None):  # noqa: N802 - QGIS API
        """A message for ``pushWidget(message, level, duration)``."""
        return WrappedMessage(str(text), parent=parent)

    def pushMessage(self, text, level=Qgis.MessageLevel.Info, duration=-1):  # noqa: N802 - QGIS API
        """Show ``text``. ``duration``: seconds on screen, 0 until it is
        closed, -1 for what QGIS gives the level."""
        if duration < 0:
            duration = QgsMessageBar.defaultMessageTimeout(level)
        item = WrappedMessage(str(text), level, duration)
        self.pushItem(item)
        return item
