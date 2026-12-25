"""Check conductors: the review panel of the "Power line clearance" tool.

It opens the folder of a result and shows it span by span: a list with the
conductors that need a look first, the profile along the span, and the
cross-section at any place of it. A conductor is approved or rejected, and
a fit is corrected where it is seen: move an attachment, leave points out,
fit on chosen points, draw a missing conductor with three clicks, join two
parts, divide one. "Update distances" measures again with the corrections.

The changes themselves are made by utils/powerline_review.py.
"""
import html
import logging
import os
import time
from pathlib import Path

import numpy as np
from qgis.core import (
    QgsCoordinateReferenceSystem, QgsGeometry, QgsPointXY, QgsProject, QgsRectangle, QgsWkbTypes,
)
from qgis.gui import QgsRubberBand
from qgis.PyQt.QtCore import QEvent, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QColor, QKeySequence
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import powerline_rules as rules
from ..utils.compat import scoped_enum
from ..utils.powerline_review import BESIDE_CURVE, STATE, Review, ReviewError
from . import theme
from .section_view import BOX, LOOK, PICK, Curve, SectionView, shown_colours

_LOG = logging.getLogger(__name__)
try:
    from qgis.core import Qgis as _Qgis
    _LINE = _Qgis.GeometryType.Line
except AttributeError:
    _LINE = scoped_enum(QgsWkbTypes, "GeometryType", "LineGeometry")

TITLE = "Check conductors"
_ROLE = Qt.ItemDataRole.UserRole
RED, BLUE, GREEN, GREY, YELLOW = "#C81E1E", "#1A73E8", "#12813A", "#969BA5", "#AA8C00"
BROWN = "#8C7864"
# A curve is drawn in the colour of its status; "" is the ink of the theme.
STATUS_COLOURS = {"to check": RED, "approved": BLUE, "ok": "", "rejected": GREY}
STATUS_TEXT = {"to check": "to check", "approved": "approved", "ok": "fitted", "rejected": "rejected"}
# Colours of the points: what each class of the run is.
KIND_COLOURS = {"wire": (26, 115, 232), "pole": (90, 80, 160), "vegetation": (70, 150, 80),
                "building": (176, 60, 60), "ground": (150, 132, 110), "other": (125, 130, 140)}
SAVE_FIRST = "Save"
THICKNESS = {"m": 3.0, "ft": 10.0}                  # of the cross-section, as it starts


def same_place(a, b) -> bool:
    """Whether two paths are one folder, also through a link or a mapped drive."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class LineReviewDock(QDockWidget):
    """The panel. One result folder at a time."""

    update_requested = pyqtSignal(str)              # result folder, saved
    closed = pyqtSignal()

    def __init__(self, iface, parent=None):
        super().__init__(TITLE, parent)
        self.setObjectName("AerialLidarLineReview")
        self.iface = iface
        self.review = None
        self.span = self.selected = self.frame = None
        self.on_span = False                        # the question is about the span, not a conductor
        self.on_place = False                       # a close place is marked: no button acts on the cable behind it
        self.station = 0.0
        self.picking = []                           # places clicked for a new conductor
        self._cut = (np.empty(0, np.int64), np.empty((0, 3)))
        self._crs_of = None
        self.boxing = ""                            # "leave" or "only"
        self._profile = self._near = None
        self._busy = False
        self._measuring = None                      # the folder whose distances are being measured again
        self._note = None                           # (folder, text) said when that result is open again
        self._closed = None                         # (folder, unit) to open again when the panel is shown
        self._instruction = False                   # the message says what to click next
        self._place = None                          # the close place that is shown
        self._second = None                         # the conductor that waits for its other part
        self._parts = []                            # conductors of other spans that may be it
        self._bands = []
        self._build()
        self._refresh_buttons()

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------
    def _button(self, text, tip, slot, row, checkable=False):
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setCheckable(checkable)
        button.setAutoDefault(False)
        (button.toggled if checkable else button.clicked).connect(slot)
        row.addWidget(button)
        return button

    def _build(self):
        body = QWidget()
        box = QVBoxLayout(body)
        box.setContentsMargins(6, 6, 6, 6)
        box.setSpacing(5)

        first = QHBoxLayout()
        first.setSpacing(5)
        self.approve_button = self._button("Approve", "The curve follows the cable; of a span: it is as it should be (A)",
                                           self._approve, first)
        self.reject_button = self._button(
            "Reject", "Not a conductor, or a wrong one: it stays in the list and is not measured. For a span without "
            "any: no line hangs there (R)", self._reject, first)
        self.next_button = self._button("Next to check", "Go to the next conductor that needs a look (N)",
                                        self.go_to_next, first)
        first.addSpacing(10)
        self.leave_button = self._button(
            "Leave points out", "Draw a box around points that do not belong to the cable: the conductor is fitted "
            "again without them", lambda on: self._start_box("leave", on), first, True)
        self.only_button = self._button(
            "Fit on a box", "Draw a box around points of the cable: the conductor is fitted on the wire points "
            "inside it only", lambda on: self._start_box("only", on), first, True)
        self.add_button = self._button(
            "Add conductor", "Click three places of a cable that has no curve: near its two ends and in between. "
            "A click near a point takes that point", self._start_add, first, True)
        self.divide_button = self._button("Divide here", "Cut the conductor at the cross-section", self._divide, first)
        self.join_button = self._button(
            "Join with...", "Then click the other part of the same cable", self._start_join, first, True)
        first.addSpacing(10)
        self.undo_button = self._button("Undo", "Take the last change back (Ctrl+Z)", self._undo, first)
        self.redo_button = self._button("Redo", "Make it again (Ctrl+Y)", self._redo, first)
        first.addStretch(1)
        self.save_button = self._button(SAVE_FIRST, "Write the corrections into the result folder", self.save, first)
        self.update_button = self._button(
            "Update distances", "Save, then measure again with these conductors", self._update_distances, first)
        box.addLayout(first)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.tabs = QTabWidget()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Span / conductor", "Status", "Reason"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.currentItemChanged.connect(self._on_tree)
        self.tabs.addTab(self.tree, "Conductors")
        self.places = QTableWidget(0, 5)
        self.places.setHorizontalHeaderLabels(["Distance", "Object", "Span", "Position", "Station"])
        self.places.verticalHeader().setVisible(False)
        self.places.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.places.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.places.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.places.itemSelectionChanged.connect(self._on_place)
        # The row that is marked already can be chosen again.
        self.places.cellClicked.connect(lambda *_cell: self._on_place())
        self.tree.itemClicked.connect(lambda item, _column: self._on_tree(item))
        self.tabs.addTab(self.places, "Close places")
        self.split.addWidget(self.tabs)
        self.profile = SectionView("Profile along the span")
        self.section = SectionView("Cross-section", equal=True, mirror=True)
        self.section.sides = ("left", "right")
        self.split.addWidget(self.profile)
        self.split.addWidget(self.section)
        self.split.setStretchFactor(0, 2)
        self.split.setStretchFactor(1, 5)
        self.split.setStretchFactor(2, 3)
        self.split.setSizes([330, 720, 420])
        self.tabs.setMinimumWidth(240)
        box.addWidget(self.split, 1)

        last = QHBoxLayout()
        last.setSpacing(6)
        last.addWidget(QLabel("Cross-section at"))
        self.station_spin = QDoubleSpinBox()
        self.station_spin.setDecimals(1)
        self.station_spin.setKeyboardTracking(False)
        self.station_spin.valueChanged.connect(lambda value: self.set_station(value / self._factor()))
        last.addWidget(self.station_spin)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._on_slider)
        last.addWidget(self.slider, 1)
        last.addWidget(QLabel("Thickness"))
        self.thickness_spin = QDoubleSpinBox()
        self.thickness_spin.setRange(0.2, 160.0)
        self.thickness_spin.setSingleStep(0.5)
        self.thickness_spin.setDecimals(1)
        self.thickness_spin.setValue(3.0)
        self.thickness_spin.valueChanged.connect(lambda _v: self._draw_section(keep=True))
        last.addWidget(self.thickness_spin)
        self.follow_check = QCheckBox("Follow on the map")
        self.follow_check.setToolTip("Centre the map on the span that is shown")
        self.follow_check.setChecked(True)
        last.addWidget(self.follow_check)
        self.open_button = self._button("Open result...", "Check another result: choose its output folder",
                                        self._choose_result, last)
        box.addLayout(last)
        below = QHBoxLayout()
        self.message = QLabel("")
        self.message.setTextFormat(Qt.TextFormat.PlainText)      # it quotes names out of the result
        self.message.setWordWrap(True)
        below.addWidget(self.message, 1)
        self.legend = QLabel("")
        self.legend.setToolTip("Colours of the points. The curves: black or white fitted, blue approved, red to check, "
                               "grey rejected; dashed where the cable has no points, thin when they belong to another span")
        below.addWidget(self.legend)
        box.addLayout(below)
        self.setWidget(body)

        self.profile.station_moved.connect(self.set_station)
        self.profile.clicked.connect(self._on_profile_click)
        self.section.clicked.connect(self._on_section_click)
        self.profile.curve_clicked.connect(self._on_curve)
        self.section.curve_clicked.connect(self._on_curve)
        self.profile.boxed.connect(lambda *b: self._on_box("profile", *b))
        self.section.boxed.connect(lambda *b: self._on_box("section", *b))
        self.profile.dragged.connect(self._on_handle)
        for keys, slot in (("A", self._approve), ("R", self._reject), ("N", self.go_to_next),
                           ("Esc", self._stop_modes), ("Ctrl+Z", self._undo), ("Ctrl+Y", self._redo)):
            shortcut = QShortcut(QKeySequence(keys), body)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)           # a key that is held must not answer for conductors nobody saw
            shortcut.activated.connect(slot)

    # ------------------------------------------------------------------
    # Opening and closing
    # ------------------------------------------------------------------
    def _factor(self):
        return 1.0 / 0.3048 if self.unit == "ft" else 1.0

    unit = "m"

    def open_folder(self, folder, unit="m") -> bool:
        """Show the result in ``folder``. False when it holds none."""
        # A result that cannot be opened leaves the one that is open as it is.
        same = self.review is not None and same_place(folder, self.review.folder)
        try:
            review = Review(folder)
        except ReviewError as exc:
            text, saved = str(exc), same and self.review.changed
        else:
            text = ""
        if text:
            told = self.message.text()
            left = same and self.leave_result()
            if same and not left and self.message.text() != told:
                text = f"{self.message.text()} {text}"          # the corrections could not be saved
            if left:
                if saved and self._closed is None and self._note is None:
                    # The corrections were saved into this folder just now, and its two files with them.
                    try:
                        Review(folder)
                        return self.open_folder(folder, unit)
                    except ReviewError:
                        text = f"The corrections were saved in {folder}. {text}"
                if self._note is not None:
                    text, self._note = f"{self._note[1]} {text}", None
                if self._closed is not None:
                    # Its corrections were given up, and it cannot be read again.
                    self._empty()
            elif self.review is None:
                self._empty()
            self.tell(text, RED)
            return False
        changed = self.review is not None and self.review.changed
        if not self.leave_result():
            return False
        if same and changed:
            review = Review(folder)                 # with what was saved just now
        # Measured again: go on where the user was.
        back = None
        if same and self.span is not None and self.review is not None:
            back = (self.review.spans[self.span]["name"] if self.span >= 0 else None,
                    self._name(self.selected) if self.selected is not None else None, self.station)
        self._closed = None
        note = ""
        if self._note is not None:
            note = self._note[1] if same_place(self._note[0], folder) else ""
            self._note = None
        note = " ".join(part for part in (note, self._offer_unsaved(review)) if part)
        waiting = [str(path) for path in review.waiting() if str(path) not in note]
        self.review, self.unit = review, unit
        self.span = self.selected = self.frame = None
        self.on_span = False
        for view in (self.profile, self.section):
            view.unit, view.factor, view.base = unit, self._factor(), review.base
        self.station_spin.setSuffix(f" {unit}")
        if self.thickness_spin.suffix() != f" {unit}":
            self.thickness_spin.setSuffix(f" {unit}")
            self.thickness_spin.setValue(THICKNESS[unit])
        self._place = None
        self._show_legend()
        self.setWindowTitle(f"{TITLE}: {Path(folder).name}")
        self._fill()
        if not (back is not None and self._go_back(*back)) and not self.go_to_next(quiet=True) and review.spans:
            self.show_span(review.order()[0])
        if self._locked():
            self.tell("The distances of this result are being measured again: corrections can be made when that is "
                      "finished.", YELLOW)
        elif review.state.get("review_pending"):
            self.tell("This result holds corrections that were saved but not measured yet: click Update "
                      "distances.", YELLOW)
        elif review.changed:
            self.tell("The unsaved corrections are back: save them, or click Update distances.", YELLOW)
        else:
            self.tell(self._opening(again=back is not None))
        if waiting:
            self.tell(f"{self.message.text()} Corrections of an earlier time that were never saved wait in {', '.join(waiting)}: "
                      "open that folder with 'Open result...' to take them back.", YELLOW)
        if note:
            self.tell(f"{note} {self.message.text()}", RED)
        return True

    def _empty(self):
        """No result is shown any more."""
        self.review = self.span = self.selected = self.frame = self._closed = None
        self.on_span, self._busy = False, True
        self.tree.clear()
        self.places.setRowCount(0)
        self.tabs.setTabText(1, "Close places")
        self._busy = False
        self.clear_map()
        for view in (self.profile, self.section):
            view.set_points(np.empty((0, 2)), np.empty((0, 3), np.uint8))
            view.set_curves([])
            view.set_overlays()
        self.setWindowTitle(TITLE)
        self._stop_modes()
        self._refresh_buttons()

    def _opening(self, again=False) -> str:
        """The first sentence about a result: what is left to do, and what
        an empty list does not mean."""
        review = self.review
        left, asked, loose = (len(found) for found in (review.left_to_check(), review.spans_to_check(),
                                                       review.loose_to_check()))
        status = [review.span_status(i) for i in review.order()]
        said = ["Measured again."] if again else []
        if left:
            said.append(f"{left} conductor(s) to check. Does the curve follow the points in both views? Approve it, "
                        "correct it, or reject it.")
        if asked:
            said.append(f"Spans with a question: {asked}.")
        unseen = [f"{status.count(name)} {name}" for name in (rules.PARTLY, rules.NOT_ASSESSED) if name in status]
        if unseen:
            said.append(f"Spans: {status.count(rules.MEASURED)} measured, {', '.join(unseen)} (the reason is in the list). "
                        "Nothing listed there does not mean that nothing is close.")
        remarks = sum(c["status"] == "approved" and bool(c.get("reasons")) for c in review.conductors)
        rejected = sum(c["status"] == "rejected" and not c.get("deleted") for c in review.conductors)
        if remarks:
            said.append(f"Approved with a remark: {remarks} conductor(s).")
        if rejected:
            said.append(f"Rejected and not measured: {rejected} conductor(s).")
        if loose:
            said.append(f"Short pieces of wire in no span, not measured: {loose}. They are at the end of the list: approve "
                        "one to have it measured, or reject it.")
        elif not left and not asked:
            said.append("Every conductor was fitted without a remark. Look at some of them all the same, above all where "
                        "something is close." if not remarks and not unseen and not rejected
                        else "Nothing is left to answer.")
        return " ".join(said)

    def _go_back(self, span, conductor, station) -> bool:
        """The place where the user was in the result before this one."""
        number = next((i for i, s in enumerate(self.review.spans) if s["name"] == span), None)
        k = next((k for k, c in enumerate(self.review.conductors) if c["name"] == conductor), None)
        if number is None and (k is None or self.review.conductors[k]["span"] >= 0):
            return False
        if k is not None and (number is None or self.review.conductors[k]["span"] == number):
            self.select(k)
        else:
            self.show_span(number)
        self.set_station(station)
        return True

    def _choose_result(self):
        """Another result than the one the tool's panel has at hand."""
        start = str(self.review.folder.parent) if self.review is not None else ""
        folder = QFileDialog.getExistingDirectory(self, "Folder of a result", start)
        if not folder:
            return
        if not self.has_result(folder):
            self.tell(f"{folder} holds no result of Power line clearance.", RED)
            return
        from ..processing.powerline_algorithm import result_unit
        self.open_folder(folder, result_unit(folder))

    def _show_legend(self):
        named = self.review.state["settings"].get("classes") or {}
        paper = self.section._colours_of_theme()[1]
        parts = []
        for kind, colour in KIND_COLOURS.items():
            if named.get(kind) or kind == "other":
                shade = QColor(*(int(v) for v in shown_colours([colour], paper)[0]))
                parts.append(f'<span style="color:{shade.name()}">\u25A0</span>&nbsp;{html.escape(kind)}')
        self.legend.setText(" ".join(parts))

    def _offer_unsaved(self, review) -> str:
        """Corrections that were not saved when QGIS closed. Returns what
        there is to say about them."""
        when = review.aside()
        if when is None:
            return ""
        buttons = QMessageBox.StandardButton
        text = time.strftime("%d %B %Y, %H:%M", time.localtime(when))
        answer = QMessageBox.question(
            self, TITLE, f"Corrections of this result made until {text} were not saved when QGIS closed.\n\n"
                         "Yes: take them back. No: delete them. Cancel: decide later.",
            buttons.Yes | buttons.No | buttons.Cancel, buttons.Yes)
        if answer == buttons.No:
            review.drop_aside()
        elif answer != buttons.Yes:
            return "The unsaved corrections are kept: they are offered again at the next opening."
        else:
            try:
                review.take_aside()
            except ReviewError as exc:
                return str(exc)
        return ""

    def _locked(self) -> bool:
        """Whether the result that is open is being measured again."""
        return self._measuring is not None and self.review is not None and same_place(self._measuring, self.review.folder)

    def set_measuring(self, on, failed=""):
        """While the distances are measured again nothing can be corrected:
        the run replaces the result with the conductors it started with."""
        self._measuring = str(self.review.folder) if on and self.review is not None else None
        if self.review is None:
            return
        self._stop_modes()
        self._refresh_buttons()
        if on:
            self.tell("Measuring again with these conductors: follow it in the panel of the tool. Corrections can be "
                      "made again when it is finished.")
        elif failed:
            self.tell(failed, RED)

    def not_measured(self, text):
        """An update that did not start: another one may be going on still."""
        if self.review is not None:
            self._refresh_buttons()
            self.tell(text, RED)

    def leave_result(self) -> bool:
        """Ask what to do with unsaved corrections. False: stay here."""
        if self.review is None or not self.review.changed:
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(self, TITLE, "The corrections of this result are not saved. Save them?",
                                      buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save)
        if answer == buttons.Cancel:
            return False
        if answer == buttons.Save:
            return self.save()
        if self.review.aside_taken:
            self.review.drop_aside()
        # What is on the screen is not the result any more: it is read again
        # when the panel is shown again.
        self._closed = (str(self.review.folder), self.unit)
        self.review.changed = False
        return True

    def closeEvent(self, event):  # noqa: N802 - Qt API
        if not self.leave_result():
            event.ignore()
            return
        self.clear_map()
        if self._closed is not None:
            self.review = None
        super().closeEvent(event)
        self.closed.emit()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self.review is None and self._closed is not None:
            QTimer.singleShot(0, self._open_again)
        elif self.review is not None and self.frame is not None and not self._bands:
            self._draw_map()

    def _open_again(self):
        """After corrections were discarded and the panel closed and shown."""
        if self.review is None and self._closed is not None:
            self.open_folder(*self._closed)

    def shutdown(self):
        """The plugin is being unloaded, or QGIS closes: nothing stays on the
        map, and corrections that were not saved are put aside."""
        self.clear_map()
        if self.review is not None and self.review.changed:
            try:
                self.review.put_aside()
            except (OSError, ValueError):
                _LOG.warning("The unsaved corrections could not be kept", exc_info=True)
        self.review = None

    def changeEvent(self, event):  # noqa: N802
        if event.type() == QEvent.Type.PaletteChange:
            self.profile.update()
            self.section.update()
        super().changeEvent(event)

    def tell(self, text, colour=None, instruction=False):
        self._instruction = instruction
        self.message.setText(text)
        if colour:
            theme.set_tone(self.message, colour)
        else:
            theme.set_muted(self.message)

    # ------------------------------------------------------------------
    # Lists
    # ------------------------------------------------------------------
    def _fill(self):
        """The two lists, from the state."""
        self._busy = True
        try:
            self.tree.clear()
            review = self.review
            groups = [(i, review.spans[i]["name"], review.span_status(i)) for i in review.order()]
            loose = [k for k, c in enumerate(review.conductors) if c["span"] < 0 and not c.get("deleted")]
            for i, name, status in groups:
                item = self._row(name, status, "; ".join(review.reasons(i)))
                item.setData(0, _ROLE, ("span", i))
                self.tree.addTopLevelItem(item)
                self._children(item, review.members(i))
                item.setExpanded(status != "measured")
            if loose:
                item = self._row("Loose wires", "", "in no span, not measured unless approved")
                item.setData(0, _ROLE, ("loose", -1))
                self.tree.addTopLevelItem(item)
                self._children(item, loose)
            self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            table = sorted(review.state.get("places") or [], key=lambda p: p["distance"])
            self.places.setRowCount(len(table))
            for row, place in enumerate(table):
                name = review.spans[place["span"]]["name"] if place["span"] >= 0 else ""
                values = (f"{place['distance'] * self._factor():.2f} {self.unit}", place["kind"], name, place["where"],
                          f"{place['station'] * self._factor():.0f}")
                for column, text in enumerate(values):
                    cell = QTableWidgetItem(text)
                    if column == 0:
                        cell.setData(_ROLE, place["id"])
                        cell.setForeground(theme.tone({1: RED, 2: YELLOW}.get(place["level"], BROWN)))
                    self.places.setItem(row, column, cell)
            self.places.resizeColumnsToContents()
            self.tabs.setTabText(1, f"Close places ({len(table)})")
        finally:
            self._busy = False
        self._refresh_buttons()

    def _row(self, name, status, reason):
        """A row of the list; its reason is whole in the tooltip."""
        reason = rules.in_unit(reason, self.unit)
        item = QTreeWidgetItem([name, status, reason])
        if reason:
            for column in range(3):
                item.setToolTip(column, html.escape(f"{name}: {reason}", quote=False))
        return item

    def _children(self, item, members):
        for k in members:
            record = self.review.conductors[k]
            child = self._row(record["name"].rsplit(" / ", 1)[-1] if item.data(0, _ROLE)[0] == "span"
                              else record["name"], STATUS_TEXT.get(record["status"], record["status"]),
                              "; ".join(record.get("reasons") or []) or
                              ("" if record["fit"] == "automatic" else f"fit: {record['fit']}"))
            child.setData(0, _ROLE, ("conductor", k))
            colour = STATUS_COLOURS.get(record["status"], GREY)
            if colour:
                child.setForeground(1, theme.tone(colour))
            item.addChild(child)

    def _item_of(self, k):
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                if top.child(j).data(0, _ROLE) == ("conductor", k):
                    return top.child(j)
        return None

    def _on_tree(self, item, _previous=None):
        if self._busy or item is None or self.review is None:
            return
        kind, number = item.data(0, _ROLE)
        if self._second is not None and kind == "conductor" and number != self._second:
            # The row of the other part. (Later: the list is filled again by it.)
            first, review = self._second, self.review
            self._second = None
            QTimer.singleShot(0, lambda: self._join(first, [number]) if self.review is review else None)
            return
        if kind == "span":
            self.show_span(number)
            self._ask_about(number)
        elif kind == "conductor":
            self.select(number)
            self._tell_conductor(number)
        else:
            # The heading of the loose wires stands for none of them.
            self.on_span, self.selected = False, None
            self._stop_modes()
            self._refresh_buttons()
            self.tell("Pieces of wire in no span: choose one to see it.")

    def _on_place(self):
        if self._busy or self.review is None:
            return
        rows = self.places.selectionModel().selectedRows()
        if not rows:
            return
        number = self.places.item(rows[0].row(), 0).data(_ROLE)
        place = next((p for p in self.review.state["places"] if p["id"] == number), None)
        if place is not None:
            self.show_place(place)

    def show_place(self, place):
        self._place = place["id"]
        if self.review.conductors[place["conductor"]].get("deleted"):
            self.show_span(place["span"])
        else:
            self.select(place["conductor"], self.review.conductors[place["conductor"]]["span"])
        self.on_place = True
        self._refresh_buttons()
        self._overlays()
        at = self.frame.local(np.array(place["point"]))
        self.set_station(float(at[0]))
        x, y = float(at[1]), float(at[2])
        size = max(2.5 * place["distance"], 6.0)
        self.section.show_range(x - size, x + size, y - size, y + size, 0.0)
        assumed = rules.assumed_text(self.review.state["settings"], self.unit)
        self.tell(f"Place {place['id']}: {place['kind']} {place['distance'] * self._factor():.2f} {self.unit} from the "
                  f"conductor ({place['where']}); horizontal {place['horizontal'] * self._factor():.2f}, vertical "
                  f"{place['vertical'] * self._factor():.2f} {self.unit}."
                  + ("" if place["seen"] else " The conductor has no points here: its position is extended.")
                  + ("" if assumed == "as surveyed" else " This is the distance to the nearest position of the conductor "
                     f"({assumed}); the curve is drawn as surveyed.")
                  + ("" if self.review.holds(place) else " The conductor was corrected since: click Update distances.")
                  + " To correct the conductor, click its curve first.")

    # ------------------------------------------------------------------
    # Showing a span
    # ------------------------------------------------------------------
    def select(self, k, span=None):
        """Show conductor ``k`` in its span."""
        if self.review is None:
            return
        record = self.review.conductors[k]
        self.selected = k
        self.on_span = False
        self.show_span(record["span"] if span is None else span, k)

    def _mark_row(self):
        """The marked row is what the buttons act on: a span or a conductor."""
        wanted = ("span", self.span) if self.on_span else ("conductor", self.selected)
        item = None
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for row in [top] + [top.child(j) for j in range(top.childCount())]:
                if row.data(0, _ROLE) == wanted:
                    item = row
                    break
            if item is not None:
                break
        if item is not self.tree.currentItem():
            self._busy = True
            try:
                self.tree.setCurrentItem(item)
            finally:
                self._busy = False

    def show_span(self, span, conductor=None):
        review = self.review
        self.on_place = False
        members = review.members(span) if span >= 0 else ([conductor] if conductor is not None else [])
        if conductor is None:
            conductor = next((k for k in members if review.conductors[k]["status"] == "to check"),
                             members[0] if members else None)
        # (An open span is as long as its cables: joined with another part, it is longer.)
        frame = review.frame(span, conductor)
        same = span == self.span and span >= 0 and self.frame is not None and (
            abs(frame.length - self.frame.length) + float(np.hypot(*(frame.origin - self.frame.origin))) < 1.0)
        self.span, self.selected = span, conductor
        if not same:
            self.frame = frame
            self._near = review.points_near(self.frame)
            self._profile = None
            self.station = 0.5 * self.frame.length
        self._stop_modes()
        self._draw_profile(keep=same)
        self.set_station(self.station, redraw=False)
        self._draw_section(keep=same)
        self._draw_map()
        self._refresh_buttons()
        self._mark_row()

    def _colours(self, codes):
        table = np.full((256, 3), KIND_COLOURS["other"], np.uint8)
        for kind, numbers in (self.review.state["settings"].get("classes") or {}).items():
            for code in numbers:
                table[code] = KIND_COLOURS.get(kind, KIND_COLOURS["other"])
        return table[codes]

    def _wire(self):
        """Wire points of the span, once per span: (indices, points)."""
        if self._profile is None:
            index, points, _owner = self.review.wire_near(self.frame)
            self._profile = (index, points)
        index, points = self._profile
        return index, points, self.review.owner[index]

    def _shown(self):
        return self.review.members(self.span) if self.span >= 0 else [self.selected]

    def _strip(self):
        """How far across the line the profile looks: beyond the cables as far
        as objects are listed."""
        across = [abs(self.review.path(k, self.frame, 5)[0][:, 1]).max() for k in self._shown() if k is not None]
        beside = max(3.0, float(self.review.state["settings"].get("far") or 0.0) + 0.5)
        return max([4.0] + [min(a + beside, 25.0) for a in across])

    def _others(self, wire, owner):
        """Conductors of other spans whose points are in the view: they are
        drawn thin, so that their points are not taken for a missing cable."""
        shown = set(self._shown())
        # (Beyond the supports begin the cables of the next spans.)
        near = owner[(np.abs(wire[:, 1]) <= self._strip()) & (wire[:, 0] > 2.0) & (wire[:, 0] < self.frame.length - 2.0)]
        numbers, count = np.unique(near[near >= 0], return_counts=True)
        return [int(k) for k, n in zip(numbers, count) if n >= 5 and int(k) not in shown
                and not self.review.conductors[int(k)].get("deleted")]

    def _draw_profile(self, keep=False):
        review, frame = self.review, self.frame
        wide = self._strip()
        near, codes = self._near
        inside = np.abs(near[:, 1]) <= wide
        # The points of the cables are drawn from the wire table, at full density.
        wires = (review.state["settings"].get("classes") or {}).get("wire") or []
        inside &= ~np.isin(codes, wires)
        index, wire, owner = self._wire()
        strong = owner == self.selected if self.selected is not None else np.zeros(len(index), bool)
        self.profile.set_points(np.vstack([near[inside][:, [0, 2]], wire[:, [0, 2]]]),
                                np.vstack([self._colours(codes[inside]),
                                           np.tile(np.array(KIND_COLOURS["wire"], np.uint8), (len(wire), 1))]),
                                np.concatenate([np.zeros(int(inside.sum()), bool), strong]))
        curves, low, high = [], [], []
        for k in self._shown():
            if k is None:
                continue
            path, seen = review.path(k, frame)
            record = review.conductors[k]
            chosen = k == self.selected
            curves.append(Curve(k, path[:, [0, 2]], STATUS_COLOURS.get(record["status"], GREY), seen,
                                band=2.0 * review.uncertainty(k) if chosen else None, bold=chosen))
            low.append(path[:, 2].min())
            high.append(path[:, 2].max())
        curves.sort(key=lambda c: c.bold)
        others = self._others(wire, owner)
        for k in others + [k for k in self._parts if k not in others]:
            path, seen = review.path(k, frame)
            curves.insert(0, Curve(k, path[:, [0, 2]], GREY, seen, width=1.4 if k in self._parts else 0.8))
        self.profile.set_curves(curves)
        self._overlays()
        self.profile.empty_text = "" if curves or len(wire) else "No conductor in this span"
        if not keep:
            bottom = low + ([float(np.percentile(near[inside][:, 2], 5))] if inside.any() else [])
            self.profile.show_range(0.0, frame.length, min(bottom, default=0.0), max(high, default=10.0) + 1.0)

    def _overlays(self):
        review, frame = self.review, self.frame
        ink = "#5B616E"
        verticals = []
        if self.span >= 0:
            for s in review.spans[self.span]["supports"]:
                if s >= 0:
                    q = review.state["supports"][s]
                    u = float(frame.local(np.array([q["x"], q["y"], 0.0]))[0])
                    verticals.append((u, q["base"] if q["base"] is not None else q["top"] - 8.0, q["top"], ink, q["name"]))
        links, across, objects = [], [], []
        # The one that was chosen comes last, over the others.
        for place in sorted((p for p in review.places_of(self.span) if review.holds(p)),
                            key=lambda p: p["id"] == self._place):
            chosen = place["id"] == self._place
            a, b = frame.local(np.array(place["point"])), frame.local(np.array(place["place"]))
            colour = {1: RED, 2: YELLOW}.get(place["level"], BROWN)
            text = f"{place['distance'] * self._factor():.1f}"
            if chosen:
                objects.append((a, colour, f"{place['distance'] * self._factor():.2f}"))
                text = ""
            links.append((a[0], a[2], b[0], b[2], colour, text))
            if abs(a[0] - self.station) <= 0.5 * self._thickness() + 0.5:
                across.append((a[1], a[2], b[1], b[2], colour, text))
        handles = []
        if self.selected is not None and not self.picking and not self.boxing and not self.on_place:
            path, _seen = review.path(self.selected, frame, 3)
            handles = [(side, float(path[i][0]), float(path[i][2])) for side, i in ((0, 0), (1, 2))]
        marks = [(p[0], p[2], BLUE, str(n + 1)) for n, p in enumerate(self.picking)]
        marks += [(a[0], a[2], colour, text) for a, colour, text in objects]
        self.profile.set_overlays(marks, links, handles, verticals)
        self.section.set_overlays([(p[1], p[2], BLUE, str(n + 1)) for n, p in enumerate(self.picking)
                                   if abs(p[0] - self.station) < 0.5 * self._thickness() + 0.5]
                                  + [(a[1], a[2], colour, text) for a, colour, text in objects
                                     if abs(a[0] - self.station) < 0.5 * self._thickness() + 0.5], across)

    def _thickness(self):
        """Of the cross-section, in metres."""
        return self.thickness_spin.value() / self._factor()

    def _draw_section(self, keep=False):
        if self.review is None or self.frame is None:
            return
        review, frame = self.review, self.frame
        half = 0.5 * self._thickness()
        near, codes = self._near
        wires = (review.state["settings"].get("classes") or {}).get("wire") or []
        inside = (np.abs(near[:, 0] - self.station) <= half) & ~np.isin(codes, wires)
        index, wire, owner = self._wire()
        on = np.abs(wire[:, 0] - self.station) <= half
        # The cables hang and slant: their points are moved along their own
        # curve to the station, so that a thick slice stays sharp.
        moved = wire[on].copy()
        curves, heights, sides, beside = [], [], [], []
        others = self._others(wire[on], owner[on])
        for k in self._shown() + others:
            if k is None:
                continue
            path, _seen = review.path(k, frame)
            order = np.argsort(path[:, 0])
            u = path[order, 0]
            if not (u[0] - 0.5 <= self.station <= u[-1] + 0.5):
                continue
            v, z = (np.interp(self.station, u, path[order, i]) for i in (1, 2))
            own = owner[on] == k
            for i, at in ((1, v), (2, z)):
                moved[own, i] += at - np.interp(moved[own, 0], u, path[order, i])
            if k in others:
                curves.insert(0, Curve(k, [[v, z]], GREY, width=0.8, size=4.0))
                beside.append((v, z))
                continue
            record = review.conductors[k]
            curves.append(Curve(k, [[v, z]], STATUS_COLOURS.get(record["status"], GREY), width=1.8,
                                bold=k == self.selected))
            heights.append(z)
            sides.append(v)
        strong = owner[on] == self.selected if self.selected is not None else np.zeros(int(on.sum()), bool)
        self.section.set_points(np.vstack([near[inside][:, [1, 2]], moved[:, [1, 2]]]),
                                np.vstack([self._colours(codes[inside]),
                                           np.tile(np.array(KIND_COLOURS["wire"], np.uint8), (int(on.sum()), 1))]),
                                np.concatenate([np.zeros(int(inside.sum()), bool), strong]))
        self.section.set_curves(curves)
        self._cut = (index[on], moved)              # what a box in this view chooses from
        self.section.title = (f"Cross-section at {self.station * self._factor():.1f} {self.unit}, looking "
                              + self._looking())
        self._overlays()
        if not heights and beside:
            sides, heights = (list(values) for values in zip(*beside))      # only cables of other spans pass here
        if not keep:
            if heights:
                bottom = float(np.percentile(near[inside][:, 2], 5)) if inside.any() else min(heights) - 6.0
                bottom = max(bottom, min(heights) - 15.0)
                self.section.show_range(min(sides) - 6.0, max(sides) + 6.0, bottom, max(heights) + 2.0)
            elif inside.any():
                p = near[inside]
                self.section.show_range(-10.0, 10.0, float(p[:, 2].min()), float(p[:, 2].max()))

    def _looking(self):
        """The way the cross-section is seen: as somebody walking the span
        from its first support sees it."""
        supports = self.review.spans[self.span]["supports"] if self.span is not None and self.span >= 0 else (-1, -1)
        names = [self.review.state["supports"][s]["name"] if s >= 0 else "" for s in supports]
        if names[0] and names[1]:
            return f"from {names[0]} to {names[1]}"
        return f"from {names[0]} along the line" if names[0] else "along the line"

    def set_station(self, u, redraw=True):
        """Move the cross-section to ``u`` metres along the span."""
        if self.frame is None:
            return
        self.station = float(min(max(u, -5.0), self.frame.length + 5.0))
        self._busy_slider = True
        self.station_spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.station_spin.setRange(-5.0 * self._factor(), (self.frame.length + 5.0) * self._factor())
        self.station_spin.setValue(self.station * self._factor())
        self.slider.setValue(int(round(1000 * self.station / max(self.frame.length, 1e-6))))
        self.station_spin.blockSignals(False)
        self.slider.blockSignals(False)
        self.profile.set_station(self.station)
        if redraw:
            self._draw_section(keep=True)
            self._draw_map_station()

    def _on_slider(self, value):
        if self.frame is not None:
            self.set_station(value / 1000.0 * self.frame.length)

    # ------------------------------------------------------------------
    # Map
    # ------------------------------------------------------------------
    def clear_map(self):
        canvas = self.iface.mapCanvas() if self.iface is not None else None
        for band in self._bands:
            try:
                canvas.scene().removeItem(band)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._bands = []

    def _map_points(self, uvz):
        """Places of the span frame in the CRS of the map."""
        from qgis.core import QgsCoordinateTransform
        state = self.review.state
        world = self.frame.world(np.atleast_2d(uvz))
        points = [QgsPointXY(p[0] / state["xy_to_m"] + state["origin"][0], p[1] / state["xy_to_m"] + state["origin"][1])
                  for p in world]
        crs = self._crs()
        target = self.iface.mapCanvas().mapSettings().destinationCrs()
        if crs.isValid() and target.isValid() and crs != target:
            transform = QgsCoordinateTransform(crs, target, QgsProject.instance())
            points = [transform.transform(p) for p in points]
        return points

    def _crs(self):
        """CRS of the result: as its run wrote it, else of one of its layers
        in the project (not valid: it has none, and neither have its layers)."""
        if self._crs_of is None or self._crs_of[0] is not self.review:
            text = self.review.crs()
            crs = QgsCoordinateReferenceSystem()
            if text:
                crs = QgsCoordinateReferenceSystem.fromWkt(text)
                if not crs.isValid():
                    crs = QgsCoordinateReferenceSystem(text)
            else:
                for layer in QgsProject.instance().mapLayers().values():
                    source = (layer.source() or "").split("|")[0]
                    if source.lower().endswith(".gpkg") and same_place(Path(source).parent, self.review.folder):
                        crs = layer.crs()
            self._crs_of = (self.review, crs)
        return self._crs_of[1]

    def _band(self, points, colour, width):
        band = QgsRubberBand(self.iface.mapCanvas(), _LINE)
        band.setColor(QColor(colour))
        band.setWidth(width)
        band.setToGeometry(QgsGeometry.fromPolylineXY(points), None)
        self._bands.append(band)
        return band

    def _draw_map(self):
        self.clear_map()
        try:
            for k in self._shown():
                if k is None:
                    continue
                path, _seen = self.review.path(k, self.frame, 25)
                chosen = k == self.selected
                self._band(self._map_points(path), RED if chosen else BLUE, 3 if chosen else 1)
            self._draw_map_station()
            if self.follow_check.isChecked() and self.isVisible():
                ends = self._map_points(np.array([[0.0, 0, 0], [self.frame.length, 0, 0]]))
                canvas = self.iface.mapCanvas()
                extent = canvas.extent()
                box = QgsRectangle(ends[0], ends[1])
                size = max(box.width(), box.height())
                # The map moves when the span is out of sight or a small spot of it.
                if not extent.contains(box) or size < 0.2 * max(extent.width(), extent.height()):
                    box.grow(0.25 * size)
                    canvas.setExtent(box)
                    canvas.refresh()
        except Exception:
            _LOG.debug("The span could not be shown on the map", exc_info=True)

    def _draw_map_station(self):
        try:
            for band in [b for b in self._bands if getattr(b, "alc_station", False)]:
                self.iface.mapCanvas().scene().removeItem(band)
                self._bands.remove(band)
            wide = self._strip()
            band = self._band(self._map_points(np.array([[self.station, -wide, 0], [self.station, wide, 0]])), GREEN, 2)
            band.alc_station = True
        except Exception:
            _LOG.debug("The cross-section could not be shown on the map", exc_info=True)

    # ------------------------------------------------------------------
    # Corrections
    # ------------------------------------------------------------------
    def _refresh_buttons(self):
        some = self.review is not None and not self._locked()
        # The row of a span is chosen: the question is about the span, and no
        # button may act on a conductor the user did not choose.
        have = some and self.selected is not None and not self.on_span and not self.on_place
        for button in (self.leave_button, self.only_button, self.divide_button, self.join_button):
            button.setEnabled(have)
        self.reject_button.setEnabled(have or (some and self.on_span and self.span is not None and self.span >= 0
                                               and self.review.can_go(self.span)))
        self.approve_button.setEnabled(have or (some and self.on_span and self.span is not None and self.span >= 0
                                                and bool(self.review.questions(self.span))))
        self.add_button.setEnabled(some and self.frame is not None)
        self.next_button.setEnabled(self.review is not None and bool(
            self.review.left_to_check() or self.review.spans_to_check() or self.review.loose_to_check()))
        self.undo_button.setEnabled(some and bool(self.review.undo_stack))
        self.redo_button.setEnabled(some and bool(self.review.redo_stack))
        self.save_button.setEnabled(some and self.review.changed)
        self.update_button.setEnabled(some)

    def _stop_modes(self, *_args):
        self.picking, self.boxing = [], ""
        self._second = None
        if self._parts:
            self._parts = []
            if self.review is not None and self.frame is not None:
                self._draw_profile()
        for button in (self.leave_button, self.only_button, self.add_button, self.join_button):
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        for view in (self.profile, self.section):
            view.set_mode(LOOK)
        if self._instruction:
            self.tell("")
        if self.review is not None and self.frame is not None:
            self._overlays()

    def _change(self, action, done, goes=False):
        """Make one change; refused ones say why and change nothing.
        ``goes``: show the span of the conductor it gives."""
        if self._locked():
            self._stop_modes()
            self.tell("The distances are being measured again: wait until it is finished.", YELLOW)
            return False
        try:
            result = action()
        except ReviewError as exc:
            self._stop_modes()
            self.tell(rules.in_unit(str(exc), self.unit), RED)
            return False
        if isinstance(result, int) and not isinstance(result, bool):
            self.selected, self.on_span = result, False
        if goes:
            # The cable may be in another span now, or its span between other supports.
            self._fill()
            self.show_span(self.review.conductors[self.selected]["span"], self.selected)
        else:
            self._after_change()
        self.tell(done)
        return True

    def _after_change(self):
        keep, span = self.selected, self.span
        if keep is not None and (keep >= len(self.review.conductors) or self.review.conductors[keep].get("deleted")):
            keep = next(iter(self.review.members(span)), None) if span >= 0 else None
        elif keep is not None and self.review.conductors[keep]["span"] != span:
            # (Undone: it is in another span again.)
            keep = next(iter(self.review.members(span)), None) if span is not None and span >= 0 else keep
        self._fill()
        self.selected = keep
        self._stop_modes()
        self._draw_profile(keep=True)
        self._draw_section(keep=True)
        self._draw_map()
        self._refresh_buttons()
        self._mark_row()

    def _ask_about(self, span):
        """The row of a span is chosen, not one of its conductors."""
        self.on_span = True
        self._refresh_buttons()
        self._mark_row()
        self._tell_span(span)

    def _tell_span(self, span):
        record = self.review.spans[span]
        text = rules.in_unit("; ".join(self.review.reasons(span)), self.unit)
        questions = self.review.questions(span)
        if self.review.is_empty(span):
            text += (". Approve: a line hangs there, and the span stays in the result as not assessed. Reject: no line hangs "
                     "between these supports (a lamp or another pole behind the end of a line, for example), and the span goes "
                     "at the next update. A cable can be drawn with 'Add conductor'")
        elif questions:
            text += (". Look for wire points without a curve (the thin grey curves belong to other spans): add the "
                     "conductor with 'Add conductor', or click Approve if none is missing")
        self.tell(f"{record['name']}: {text or self.review.span_status(span)}.")

    def _approve(self):
        if self.on_place:
            return                                  # (the key A)
        if self.on_span:
            if self.review is None or self.span is None or self.span < 0 or not self.review.questions(self.span):
                return
            span = self.span
            if self._change(lambda: self.review.approve_span(span),
                            f"{self.review.spans[span]['name']} accepted as it is."
                            + (" It stays in the result as not assessed." if self.review.is_empty(span) else "")):
                self.go_to_next(quiet=True)
            return
        if self.selected is not None and self.review is not None:
            k = self.selected
            if self._change(lambda: self.review.set_status(k, "approved"), f"{self._name(k)} approved."):
                self.go_to_next(quiet=True)

    def _no_line(self):
        """The span that is asked about is none: no line hangs there."""
        span = self.span
        if self._change(lambda: self.review.approve_span(span, gone=True), f"{self.review.spans[span]['name']}: there is no "
                        "line here. The span goes at the next update."):
            self.go_to_next(quiet=True)

    def _reject(self):
        if self.on_place:
            return                                  # (the key R: not the cable behind the marked close place)
        if (self.on_span and self.review is not None and self.span is not None and self.span >= 0
                and self.review.can_go(self.span)):
            self._no_line()
            return
        if self.selected is not None and self.review is not None and not self.on_span:
            k = self.selected
            if self._change(lambda: self.review.set_status(k, "rejected"),
                            f"{self._name(k)} rejected: it will not be measured."):
                self.go_to_next(quiet=True)

    def _name(self, k):
        return self.review.conductors[k]["name"]

    def go_to_next(self, *_args, quiet=False) -> bool:
        if self.review is None:
            return False
        left = self.review.left_to_check()
        if not left:
            spans = self.review.spans_to_check()
            if spans:
                after = [i for i in spans if self.on_span and self.span is not None and i > self.span]
                span = (after or spans)[0]
                self.show_span(span)
                self._ask_about(span)
                return True
            loose = self.review.loose_to_check()
            if loose and not quiet:
                after = [k for k in loose if self.selected is not None and k > self.selected]
                self.select((after or loose)[0])
                self._tell_conductor(self.selected)
                return True
            if not quiet:
                self.tell("Nothing is left to check.")
            return False
        after = [k for k in left if self.selected is not None and k > self.selected]
        self.select((after or left)[0])
        self._tell_conductor(self.selected)
        return True

    def _tell_conductor(self, k):
        """What is known of a conductor, in full."""
        record = self.review.conductors[k]
        text = rules.in_unit("; ".join(record.get("reasons") or []), self.unit)
        scatter = record.get("scatter_z")
        size = "" if not scatter else (f", points scattered by {scatter * 100:.0f} cm in height" if self.unit == "m"
                                       else f", points scattered by {scatter / 0.0254:.1f} in in height")
        self.tell(f"{record['name']}: {STATUS_TEXT.get(record['status'], record['status'])}" + size
                  + (f". {text[0].upper()}{text[1:]}" if text else "") + "."
                  + (" It belongs to no span: Approve has it measured, Reject leaves it out."
                     if record["span"] < 0 and record["status"] == "to check" else ""))

    def _undo(self):
        if self.review is not None and not self._locked():
            text = self.review.undo()
            if text:
                self._show_step(f"Undone: {text.lower()}")

    def _redo(self):
        if self.review is not None and not self._locked():
            text = self.review.redo()
            if text:
                self._show_step(f"Done again: {text.lower()}")

    def _show_step(self, text):
        """Go to what an undo or redo changed, and name it."""
        k, span = self.review.last
        if k is not None and (k >= len(self.review.conductors) or self.review.conductors[k].get("deleted")):
            k = None
        if k is not None:
            self.selected, self.on_span = k, False
            text += f", {self._name(k)}"
        elif span is not None and span >= 0:
            text += f", {self.review.spans[span]['name']}"
        if span is not None and (k is not None or span >= 0):
            self._fill()
            self.show_span(self.review.conductors[k]["span"] if k is not None else span, k)
        else:
            self._after_change()
        self.tell(f"{text}.")

    def _start_box(self, what, on):
        self._stop_modes()
        if not on or self.selected is None:
            return
        self.boxing = what
        button = self.leave_button if what == "leave" else self.only_button
        button.blockSignals(True)
        button.setChecked(True)
        button.blockSignals(False)
        for view in (self.profile, self.section):
            view.set_mode(BOX)
        self._overlays()
        self.tell("Draw a box in the profile or in the cross-section around the "
                  + ("points that do not belong to this cable." if what == "leave" else "wire points of this cable.")
                  + " Esc: give up.", instruction=True)

    def _on_box(self, view, x0, y0, x1, y1):
        k, what = self.selected, self.boxing
        if view == "profile":
            index, points, owner = self._wire()
            inside = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 2] >= y0) & (points[:, 2] <= y1)
        else:
            # The points as they are drawn: moved along their curve to the station.
            index, points = self._cut
            owner = self.review.owner[index]
            inside = (points[:, 1] >= x0) & (points[:, 1] <= x1) & (points[:, 2] >= y0) & (points[:, 2] <= y1)
        if what == "leave":
            chosen = index[inside & (owner == k)]
            if len(chosen) == 0:
                self.tell("No point of this conductor lies in the box. Its points are the larger ones.", RED)
                return
            if self._change(lambda: self.review.fit_again(k, leave_out=chosen) and None,
                            f"Fitted again without {len(chosen)} points."):
                self._tell_sureness(k)
        elif what == "only":
            free = self.review.free()[index] & (owner != k)
            if view == "profile":
                # Cables side by side lie on each other here: a free point
                # counts when it is close to this one across the line too.
                path, _seen = self.review.path(k, self.frame)
                order = np.argsort(path[:, 0])
                free &= np.abs(points[:, 1] - np.interp(points[:, 0], path[order, 0], path[order, 1])) <= BESIDE_CURVE
            chosen = index[inside & ((owner == k) | free)]
            before = self.review.conductors[k].get("scatter_v") or 0.0
            if self._change(lambda: self.review.fit_again(k, only=chosen) and None,
                            f"Fitted on the {len(chosen)} wire points of the box."):
                after = self.review.conductors[k].get("scatter_v") or 0.0
                if after > max(0.2, 3.0 * before):
                    self.tell(f"{self.message.text()} They are spread by {after * self._factor():.1f} {self.unit} across the "
                              "line: the box probably holds two cables. Undo, and draw it in the cross-section.", RED)
                else:
                    self._tell_sureness(k)

    def _tell_sureness(self, k):
        """After a fit on fewer points: how well the rest of the cable is known."""
        record, unsure = self.review.conductors[k], self.review.least_sure(k)
        if unsure > rules.UNSURE_LIMIT:
            self.tell(f"{self.message.text()} It is drawn as far as before, but its height is uncertain by "
                      f"{unsure * self._factor():.1f} {self.unit} where it has no points: move its attachment there, or "
                      "fit it on points along its whole length.", RED)
        elif record["status"] == rules.TO_CHECK:
            self.tell(f"{self.message.text()} Still to check: "
                      f"{rules.in_unit('; '.join(record['reasons']), self.unit)}. Click Approve when the curve follows the "
                      "cable.")

    def _on_handle(self, side, x, y):
        k = self.selected
        if k is None:
            return
        path, _seen = self.review.path(k, self.frame, 3)
        old = path[0 if side == 0 else 2]
        # A profile gives the place along the span and the height; across, the end stays.
        place = self.frame.world(np.array([x, old[1], y]))
        if not self._change(lambda: self.review.move_end(k, side, place) and None, "Attachment moved."):
            self._overlays()

    def _start_add(self, on):
        self._stop_modes()
        if not on:
            return
        self.picking = []
        self.add_button.blockSignals(True)
        self.add_button.setChecked(True)
        self.add_button.blockSignals(False)
        for view in (self.profile, self.section):
            view.set_mode(PICK)
        self.tell("New conductor: click a place of the cable near its first end (1 of 3). In the profile, a click "
                  "takes the nearest point; in the cross-section it is exact. Esc: give up.", instruction=True)

    def _pick(self, place, guessed=False):
        """``guessed``: no point was near the click in the profile, so that its
        place across the line is that of the place before."""
        self.picking = self.picking + [np.asarray(place, dtype=float)]
        self._guessed = guessed or (len(self.picking) > 1 and self._guessed)
        if len(self.picking) < 3:
            self._overlays()
            self.tell(f"New conductor: click place {len(self.picking) + 1} of 3 "
                      + ("(in the middle of the cable)." if len(self.picking) == 1 else "(near its other end).")
                      + (" No point was near the last click: its place across the line is a guess; click in the "
                         "cross-section to be exact." if guessed else ""), YELLOW if guessed else None, instruction=True)
            return
        places, guessed = [self.frame.world(p) for p in self.picking], self._guessed
        span = self.span if self.span is not None else -1
        if not self._change(lambda: self.review.add(span, places), "Conductor added."):
            return
        said, record = ["Conductor added."], self.review.conductors[self.selected]
        there = len(self.review.points_of(self.selected))
        if record["fit"] == "drawn":
            said.append("It follows your three places only: " + (
                "no wire point lies on it." if not there else f"{there} wire points lie on it, too few to fit it."))
        elif record["reasons"]:
            reasons = rules.in_unit(f"{'; '.join(record['reasons'])}.", self.unit)
            said.append(reasons[:1].upper() + reasons[1:])          # (the names of supports stay as they are)
        if guessed and record["fit"] == "drawn":
            said.append("Its place across the line is a guess: check it in the cross-section.")
        still = [q for q in self.review.questions(span) if q["kind"] == rules.MISSING] if span >= 0 else []
        if still:
            said.append(f"This span has {still[0]['have']} now, the one next to it {still[0]['want']}: another one may be "
                        "missing.")
        self.tell(" ".join(said), RED if record["fit"] == "drawn" else None)

    def _on_profile_click(self, x, y):
        if self.review is None or self.frame is None:
            return
        if self.profile.mode != PICK:
            self.set_station(x)
            return
        # Cables side by side lie on each other in a profile: a wire point
        # that has no conductor yet comes first, then any wire point.
        near = self._near[0]
        wires = (self.review.state["settings"].get("classes") or {}).get("wire") or []
        inside = np.flatnonzero((np.abs(near[:, 1]) <= self._strip()) & ~np.isin(self._near[1], wires))
        _index, wire, owner = self._wire()
        other = np.zeros(len(inside), bool)
        i = next((found for found in (
            self.profile.nearest_point(x, y, 12, np.concatenate([other, owner < 0])),
            self.profile.nearest_point(x, y, 9, np.concatenate([other, np.ones(len(wire), bool)])),
            self.profile.nearest_point(x, y, 9)) if found is not None), None)
        if i is not None:
            self._pick(near[inside[i]] if i < len(inside) else wire[i - len(inside)])
            return
        # No point there: across the line, as the place before, or the chosen conductor.
        if self.picking:
            across = float(self.picking[-1][1])
        elif self.selected is not None:
            path, _seen = self.review.path(self.selected, self.frame)
            across = float(np.interp(x, *path[np.argsort(path[:, 0])][:, :2].T))
        else:
            across = 0.0
        self._pick([x, across, y], guessed=True)

    def _on_section_click(self, x, y):
        if self.review is not None and self.section.mode == PICK:
            self._pick([self.station, x, y])

    def _on_curve(self, keys):
        """A click on one or several curves that lie on each other."""
        own = set(self._shown())
        if self._second is not None:
            first, self._second = self._second, None
            others = [k for k in keys if k != first]            # also a thin one, of another open span
            if others:
                self._join(first, others)
                return
            self._stop_modes()
        if not any(k in own for k in keys):
            # A thin curve: a conductor of another span, which is shown then.
            self.select(keys[0])
            self._tell_conductor(keys[0])
            return
        keys = [k for k in keys if k in own]
        # A second click at the same place takes the next of them; the cable of a marked close place is taken first.
        again, self.on_span, self.on_place = not self.on_place, False, False
        self.selected = (keys[(keys.index(self.selected) + again) % len(keys)] if self.selected in keys else keys[0])
        self._after_select()

    def _join(self, first, others):
        self._change(lambda: self._join_one_of(first, others), "Joined.", goes=True)

    def _join_one_of(self, first, others):
        """Join ``first`` with the curve under the click that continues it."""
        problem = None
        for k in others:
            try:
                return self.review.join(first, k)
            except ReviewError as exc:
                problem = problem or exc
        raise problem

    def _after_select(self):
        self._draw_profile(keep=True)
        self._draw_section(keep=True)
        self._draw_map()
        self._refresh_buttons()
        self._mark_row()
        self._tell_conductor(self.selected)

    def _start_join(self, on):
        first = self.selected
        self._stop_modes()
        if not on or first is None:
            return
        self._second = first
        self.join_button.blockSignals(True)
        self.join_button.setChecked(True)
        self.join_button.blockSignals(False)
        # Beyond a long gap the other part is in a span of its own: it is shown too.
        self._parts = self.review.may_continue(first)
        if self._parts:
            self._draw_profile(keep=True)
            paths = [self.review.path(k, self.frame, 25)[0] for k in [first] + self._parts]
            u, z = (np.concatenate([path[:, i] for path in paths]) for i in (0, 2))
            self.profile.show_range(min(0.0, float(u.min())), max(self.frame.length, float(u.max())),
                                    float(z.min()) - 1.0, float(z.max()) + 1.0)
        beyond = (f" Beyond the gap: {', '.join(self._name(k) for k in self._parts[:3])}." if self._parts else "")
        self.tell(f"Join {self._name(first)}: click the curve of the other part of this cable, or its row in the list."
                  f"{beyond} Esc: give up.", instruction=True)

    def _divide(self):
        k = self.selected
        place = self.frame.world(np.array([self.station, 0.0, 0.0]))
        self._change(lambda: self.review.divide(k, place), "Divided at the cross-section.")

    # ------------------------------------------------------------------
    # Keeping
    # ------------------------------------------------------------------
    def save(self, *_args) -> bool:
        if self.review is None or self._locked():
            return False
        try:
            if self.review.replaced():
                kept, number = self.review.save_apart()
                text = ("The result in this folder was replaced since it was opened. Your corrections are saved with "
                        f"the result they belong to, in {kept}: choose that folder in 'Measure again with the conductors "
                        "checked in this result folder' (advanced parameters) to use them.")
                self._note = (str(Path(kept).parent), text)
                self._renumber(number)
                self.tell(text, RED)
                return True
            number = self.review.save()
        except ReviewError as exc:
            self.tell(str(exc), RED)
            return False
        self._renumber(number)
        text = ("Corrections saved (they cannot be undone any more). The layers and the distances still show the "
                "result before them: click Update distances.")
        if self.review.set_apart is not None:
            older = (f"The corrections of an earlier time that were never saved are now in {self.review.set_apart}, with the "
                     "result they belong to: open that folder with 'Open result...' to take them back.")
            self._note = (str(self.review.folder), older)
            text = f"{text} {older}"
        self.tell(text, YELLOW)
        return True

    def _renumber(self, number):
        """After a save: deleted conductors are gone, the others have new
        numbers."""
        self.selected = number.get(self.selected)
        if self.selected is None and self.span is not None and self.span >= 0:
            self.selected = next(iter(self.review.members(self.span)), None)
        self._after_change()
        self.review.changed = False
        self._refresh_buttons()

    def _update_distances(self):
        if self.review is None or self._locked():
            return
        if self.review.changed and not self.save():
            return
        self.update_requested.emit(str(self.review.folder))

    @staticmethod
    def has_result(folder) -> bool:
        return bool(folder) and (Path(folder) / STATE).is_file()
