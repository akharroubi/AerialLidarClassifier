"""The licences of the members' models: add a key, see the keys, remove one.

Opened from the lock screen of a members' classifier ("I have a licence
key") and from the plugin menu. Each members' model has its own key, so
the dialog lists the keys on this computer with what each unlocks. Every
button does its requests to the licence service and shows the answer in
the dialog; nothing is activated, checked or removed without a click.

The window is the same whatever classifier it was opened from: "Remove"
acts on the key selected in the list, never on "the classifier on screen".
The list is therefore always shown, and a removal is confirmed with the
name of the key and of what it unlocks.

When a key is refused because every place it has is taken, a button
frees the places of every computer that has it (after a confirmation that
says what that means), then activates it on this computer at once.

No request is made in the thread of the QGIS window. A click starts a task
of the QGIS task manager (``_RequestTask``), which asks the licence service
and writes the licence file; the window stays usable meanwhile (it shows
what is being asked, with the buttons that would start another request
greyed out) and shows the answer when the task ends. The window can be
closed while a request is under way: the request goes on, the licence file
gets its answer, and the answer is given to the plugin (``reported``),
which shows it in the QGIS message bar.

A licence file that is damaged is said here with the ways to recover, and
a button puts it aside (kept under another name) to start again.
"""

import logging
import weakref

from qgis.core import QgsApplication, QgsFeedback, QgsTask
from qgis.PyQt.QtCore import QSize, Qt, QTimer, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from ..core import licence_config
from ..core.run_lock import session_object
from ..utils import licence
from ..utils.compat import scoped_enum
from ..utils.tasks import after_finished

_LOG = logging.getLogger(__name__)
_KEY_ROLE = Qt.ItemDataRole.UserRole
_MIN_WIDTH = 480
# The requests under way. Their Python side must outlive the window that
# started them and this module (a reload of the plugin imports it again
# while a request goes on): kept for the QGIS session.
_TASKS = session_object("licence_request_tasks_v1", set)


def _task_flags():
    """Cancellable (QGIS exit) and left out of the task list in the status bar."""
    flags = scoped_enum(QgsTask, "Flag", "CanCancel")
    try:
        flags = flags | scoped_enum(QgsTask, "Flag", "Hidden")
    except AttributeError:
        _LOG.debug("This QGIS has no hidden tasks", exc_info=True)
    return flags


class _RequestTask(QgsTask):
    """One request of the licence window (``call``), in a thread of the QGIS
    task manager. ``result`` or ``error`` hold what it gave; ``done(task)``
    is then called in the QGIS window, unless it was set to None.

    When QGIS cancels the task (it is closing, and the user chose to cancel
    the tasks still running), the request stops waiting for the licence
    service at once and writes nothing more (utils.licence.stoppable), so
    the task ends within a moment and QGIS can close."""

    def __init__(self, description, call):
        super().__init__(description, _task_flags())
        self.call = call
        self.done = None
        self.ran = False
        self.result = None
        self.error = None
        self.stop = QgsFeedback()

    def cancel(self):
        self.stop.cancel()
        super().cancel()

    def stopped(self) -> bool:
        """Was the task cancelled (whatever its request had done by then)?"""
        return bool(self.stop.isCanceled())

    def run(self):
        self.ran = True
        try:
            with licence.stoppable(self.stop):
                self.result = self.call()
        except Exception as error:      # shown by the window, never lost in a thread
            self.error = error
        return True

    def finished(self, _result):
        _TASKS.discard(self)
        self.call = None
        # The window is told from the event loop, not from here: it may start
        # the next request at once (a key is activated right after its places
        # were freed), and a task added inside ``finished`` is sometimes never
        # started by QGIS (utils.tasks).
        after_finished(lambda: self._tell_window())

    def _tell_window(self):
        """In the QGIS window, after ``finished``: the answer goes to the
        window that asked, unless it let go of the request meanwhile."""
        done, self.done = self.done, None
        if done is not None:
            try:
                done(self)
            except RuntimeError:        # the window was deleted meanwhile
                _LOG.debug("The licence window of this request no longer exists", exc_info=True)
            except Exception:
                _LOG.exception("The answer of a licence request could not be shown")


class LicenceDialog(QDialog):
    """``changed`` is emitted after the state on this computer changed.
    ``reported(text, is_error)`` gives the answer of a request that ended
    while the window was closed. ``busy_changed(bool)`` follows the request
    under way."""

    changed = pyqtSignal()
    reported = pyqtSignal(str, bool)
    busy_changed = pyqtSignal(bool)
    # Emitted from another thread when the licence file was read again.
    _file_read = pyqtSignal()

    def __init__(self, parent=None, classifier_id=None):
        super().__init__(parent)
        self._classifier_id = classifier_id
        self._error_code = ""
        # Was the last request stopped by QGIS (its task cancelled)?
        self._request_stopped = False
        # The request under way (None when none) and what it is doing.
        self._task = None
        self._damaged = False
        # The key refused for want of a free place: the one the button
        # "Free the places of my other computers" acts on.
        self._full_key = None
        self.setWindowTitle("Licence of the members' models")
        self.setMinimumWidth(_MIN_WIDTH)
        # The content is in a scroll area without a frame: the window grows
        # with a long message (refusal, removal without internet) as far as
        # the screen allows (_fit), and scrolls past that, so that no line is
        # ever cut off.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)

        intro = QLabel(
            "The Railway and Power lines models are each unlocked by a licence key. A key is "
            "checked by the licence service of the plugin author; its model then downloads "
            "by itself at the first run.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.state_label = QLabel("")
        self.state_label.setWordWrap(True)
        font = self.state_label.font()
        font.setBold(True)
        self.state_label.setFont(font)
        layout.addWidget(self.state_label)

        # Said when the licence file cannot be used (damaged, or held by
        # another program), with the ways to recover.
        self.problem_label = QLabel("")
        self.problem_label.setWordWrap(True)
        self.problem_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.problem_label)
        self.problem_label.hide()
        fresh_row = QHBoxLayout()
        self.fresh_button = QPushButton("Start again with an empty licence file")
        self.fresh_button.setAutoDefault(False)
        self.fresh_button.setToolTip(
            "Puts the damaged licence file aside, after a confirmation. It is kept in the "
            "same folder under another name. The keys must then be entered again.")
        self.fresh_button.clicked.connect(self._start_fresh)
        fresh_row.addWidget(self.fresh_button)
        fresh_row.addStretch(1)
        layout.addLayout(fresh_row)
        self.fresh_button.hide()

        self.covered_label = QLabel("")
        self.covered_label.setWordWrap(True)
        layout.addWidget(self.covered_label)

        # Said when the licence service holds a newer model than this plugin carries.
        self.updates_label = QLabel("")
        self.updates_label.setWordWrap(True)
        layout.addWidget(self.updates_label)

        # One row per key on this computer, with what it unlocks: the buttons
        # below act on the selected row.
        self.keys_list = QListWidget()
        self.keys_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.keys_list.setWordWrap(True)
        self.keys_list.setSpacing(2)
        self.keys_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.keys_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.keys_list.currentRowChanged.connect(self._selection_changed)
        layout.addWidget(self.keys_list)

        add_row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.returnPressed.connect(self._activate)
        self.key_edit.textChanged.connect(self._key_edited)
        add_row.addWidget(self.key_edit, 1)
        self.activate_button = QPushButton("Activate")
        self.activate_button.setAutoDefault(False)
        self.activate_button.clicked.connect(self._activate)
        add_row.addWidget(self.activate_button)
        layout.addLayout(add_row)

        # Shown while a request is under way: what is being asked, and a bar
        # that moves (the window itself stays usable).
        busy_row = QHBoxLayout()
        self.busy_label = QLabel("")
        busy_row.addWidget(self.busy_label, 1)
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedWidth(120)
        busy_row.addWidget(self.busy_bar)
        layout.addLayout(busy_row)
        self.busy_label.hide()
        self.busy_bar.hide()

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)

        # Shown only after a key was refused because all its places are taken.
        free_row = QHBoxLayout()
        self.free_button = QPushButton("Free the places of my other computers")
        self.free_button.setAutoDefault(False)
        self.free_button.setToolTip(
            "Frees the place of every computer that has this key, after a confirmation, then "
            "activates the key on this computer. Every other computer that has the key will "
            "have to activate it again. Possible twice a year.")
        self.free_button.clicked.connect(self._free_places)
        free_row.addWidget(self.free_button)
        free_row.addStretch(1)
        layout.addLayout(free_row)
        self.free_button.hide()

        # Said while a removed key still holds its place at the licence service.
        self.waiting_label = QLabel("")
        self.waiting_label.setWordWrap(True)
        layout.addWidget(self.waiting_label)
        self.waiting_label.hide()

        row = QHBoxLayout()
        self.check_button = QPushButton("Check now")
        self.check_button.setAutoDefault(False)
        self.check_button.setToolTip("Ask the licence service about the keys of this computer now.")
        self.check_button.clicked.connect(self._check)
        row.addWidget(self.check_button)
        self.remove_button = QPushButton("Remove this key from this computer")
        self.remove_button.setAutoDefault(False)
        self.remove_button.setToolTip(
            "Removes the key selected in the list above, after a confirmation. It frees this "
            "computer's place for the key, so that the key can be activated on another "
            "computer. The models already downloaded stay on disk but are locked.")
        self.remove_button.clicked.connect(self._remove)
        row.addWidget(self.remove_button)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)

        # Nothing hidden about the payment: the way to the order and its
        # invoice is in plain view, with what is and is not charged.
        manage_row = QHBoxLayout()
        self.manage_button = QPushButton(licence_config.MANAGE_BUTTON + " ↗")
        self.manage_button.setAutoDefault(False)
        self.manage_button.setToolTip(
            "Opens the customer page of the store in your browser: your key, your order "
            "and your invoice.")
        self.manage_button.clicked.connect(self._manage)
        manage_row.addWidget(self.manage_button)
        manage_row.addStretch(1)
        layout.addLayout(manage_row)
        self.manage_note = QLabel(
            "A licence is one payment for one year. Nothing renews by itself and nothing "
            "more is charged.")
        self.manage_note.setWordWrap(True)
        layout.addWidget(self.manage_note)

        note = QLabel(
            "The internet is needed to activate a key and for the first run of its model (the "
            "download). After that the licence works without internet until its end date, "
            "which is one year after the purchase (not after the activation). It stops at the "
            f"latest {licence.grace_days()} days after the end date. When the internet is there, the "
            "plugin checks the key with the licence service about once a month. Sent to "
            "the licence service: the key (with the proof of its activation on this computer), "
            "when a key is activated, the other keys of this computer with the identifier and "
            "proof of their activation here (so that a key that replaces one of them is "
            "recognised), a random label for this "
            "installation, and the name and version of the model to download. Nothing else is "
            "sent: names, file names and usage data stay on this computer.")
        note.setWordWrap(True)
        small = note.font()
        small.setPointSizeF(max(7.0, small.pointSizeF() * 0.9))
        note.setFont(small)
        layout.addWidget(note)
        self._scroll.setWidget(body)
        # A licence file held by another program is never waited for here: the
        # window shows what was last read (and says the file is being read
        # again), the file is read again away from the QGIS window, and the
        # window follows when it was (_on_file_read, in the QGIS window).
        self._file_read.connect(self._on_file_read)
        holder = weakref.ref(self)

        def heard():
            dialog = holder()
            if dialog is not None:
                try:
                    dialog._file_read.emit()
                except RuntimeError:        # the window was deleted meanwhile
                    pass
        self._heard = heard
        licence.when_read(heard)
        self._show_state(select=self._key_covering(classifier_id))
        self._say_what_covers(classifier_id)

    # ------------------------------------------------------------------
    def sizeHint(self):  # noqa: N802 - Qt API
        """The whole content without scrolling, at the width of the window:
        QScrollArea alone would propose a small fixed height."""
        hint = super().sizeHint()
        width = max(hint.width(), self.minimumWidth())
        return hint.expandedTo(QSize(width, self._content_height(width)))

    def _content_height(self, width) -> int:
        """Height of the window that shows the whole content at ``width``."""
        scroll = getattr(self, "_scroll", None)
        body = scroll.widget() if scroll is not None else None
        if body is None:
            return 0
        # Measured as if the vertical scroll bar took its width: at full width
        # the text can just fit, and one pixel less wraps it to a scroll bar.
        inner = max(body.minimumSizeHint().width(),
                    width - 2 * scroll.frameWidth() - scroll.verticalScrollBar().sizeHint().width())
        # The scroll area gives the content at least its minimum height, which
        # can exceed its height for the width.
        height = max(body.heightForWidth(inner), body.minimumSizeHint().height())
        margins = self.layout().contentsMargins()
        return height + margins.top() + margins.bottom() + 2 * scroll.frameWidth()

    def _available(self):
        """The part of the screen the window may use (its own screen)."""
        screen = None
        try:
            screen = self.screen()
        except AttributeError:          # Qt before 5.14
            screen = None
        if screen is None:
            screen = QApplication.primaryScreen()
        return screen.availableGeometry() if screen is not None else None

    def _room(self) -> int:
        """The tallest the inside of the window can be on its screen."""
        available = self._available()
        if available is None:
            return 1 << 20
        # The title bar and borders, once the window has them (about 40 px before).
        title_bar = self.frameGeometry().height() - self.geometry().height()
        return max(200, available.height() - (title_bar if title_bar > 0 else 40))

    def _fit(self):
        """Every line in view: the window grows to its content (within the
        screen); what is still too tall scrolls, the message kept in view."""
        body = self._scroll.widget()
        body.layout().activate()
        # Never scrolled sideways: the window is at least as wide as the content
        # needs (with room for the vertical scroll bar).
        # (The window's own minimum width is set here: Qt leaves a minimum
        # width set by hand as it is.)
        margins = self.layout().contentsMargins()
        least = (body.minimumSizeHint().width() + 2 * self._scroll.frameWidth()
                 + self._scroll.verticalScrollBar().sizeHint().width()
                 + margins.left() + margins.right())
        self.setMinimumWidth(max(_MIN_WIDTH, least))
        if not self.isVisible():
            return                      # the height is done by showEvent
        room = self._room()
        width = max(self.width(), self.minimumWidth())
        wanted = min(self._content_height(width), room)
        if wanted > self.height() or self.height() > room or width > self.width():
            self.resize(width, max(wanted, min(self.height(), room)))
        available = self._available()
        if available is not None:
            frame = self.frameGeometry()
            if frame.bottom() > available.bottom():
                self.move(frame.x(), max(available.top(),
                                         frame.y() - (frame.bottom() - available.bottom())))
        if self.message.text():
            # Once the new size is laid out (Qt does it from its event loop).
            QTimer.singleShot(0, self._show_message)

    def _show_message(self):
        try:
            self._scroll.widget().layout().activate()
            self._scroll.ensureWidgetVisible(self.message, 0, 0)
        except RuntimeError:            # the window was closed meanwhile
            pass

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        self._fit()

    def _say(self, text):
        """Show ``text`` under the key field, in full."""
        self.message.setText(text)
        self._fit()

    # ------------------------------------------------------------------
    def selected_key(self):
        """The key the buttons act on: the selected row of the list."""
        item = self.keys_list.currentItem()
        return item.data(_KEY_ROLE) if item is not None else None

    @staticmethod
    def _key_covering(classifier_id):
        """The key of this computer that unlocks ``classifier_id`` (None when none does)."""
        if not classifier_id:
            return None
        for entry in licence.licences():
            if classifier_id in (entry.get("entitlements") or []):
                return entry["key"]
        return None

    def _say_what_covers(self, classifier_id):
        """Opened from a locked classifier: say that no key here is for it, so that
        the keys in the list are not taken for its own."""
        if not classifier_id or self._key_covering(classifier_id) is not None:
            return
        try:
            from ..core.registry import get_classifier
            classifier = get_classifier(classifier_id)
        except KeyError:
            return
        if not classifier.access:
            return
        others = " The keys listed here are for other models." if licence.licences() else ""
        self._say(
            f"No key on this computer unlocks the {classifier.display_name}.{others} "
            "Enter its key in the field above.")

    @staticmethod
    def _entry_of(key):
        for entry in licence.licences():
            if entry["key"] == key:
                return entry
        return None

    @staticmethod
    def _unlocked_by(entry):
        return ", ".join(licence.covered_names(entry, short=True)) or "no model of this version"

    @staticmethod
    def _row_text(entry):
        """Two short lines for one key: the key (shortened) and its model, then its state."""
        covers = ", ".join(licence.covered_names(entry, short=True)) or "nothing in this version"
        kind, sentence = licence.describe_entry(entry)
        if kind == "active" and licence.in_grace(entry):
            # Never "valid until" a date already passed: the days of grace are named.
            sentence = (f"Active, end date {licence.end_date_text(entry)} passed, usable until "
                        f"{licence.grace_end_text(entry)} ({licence.grace_days(entry)} days of grace)")
        elif kind == "active":
            until = licence.end_date_text(entry)
            sentence = "Active" + (f", valid until {until}" if until else "")
        return f"{licence.mask(entry['key'])}   {covers}\n{sentence}"

    def _show_state(self, select=None):
        entries = licence.licences()
        kind, sentence = licence.describe()
        self.state_label.setText(sentence)
        names = licence.covered_names()
        self.covered_label.setText("Unlocks: " + ", ".join(names) + "." if names else "")
        self.covered_label.setVisible(bool(names))
        updates = [update["text"] for update in licence.model_updates()]
        self.updates_label.setText("\n".join(updates))
        self.updates_label.setVisible(bool(updates))
        manageable = bool(entries) and bool(licence_config.manage_url())
        self.manage_button.setVisible(manageable)
        self.manage_note.setVisible(manageable)

        keep = select or self.selected_key()
        self.keys_list.blockSignals(True)
        self.keys_list.clear()
        for entry in entries:
            item = QListWidgetItem(self._row_text(entry))
            item.setData(_KEY_ROLE, entry["key"])
            self.keys_list.addItem(item)
            if entry["key"] == keep:
                self.keys_list.setCurrentItem(item)
        if entries and self.keys_list.currentItem() is None:
            self.keys_list.setCurrentRow(0)
        self.keys_list.blockSignals(False)
        # Every key in view without scrolling, up to a few of them.
        rows = sum(self.keys_list.sizeHintForRow(row) for row in range(self.keys_list.count()))
        gaps = 2 * self.keys_list.spacing() * self.keys_list.count()
        self.keys_list.setFixedHeight(min(rows + gaps + 2 * self.keys_list.frameWidth() + 2, 220))
        self.keys_list.setVisible(bool(entries))

        # A licence file that cannot be used: said with the ways to recover.
        problem = licence.storage_problem()
        self._damaged = problem is not None and problem["kind"] == "damaged"
        self.problem_label.setText(problem["text"] if problem else "")
        self.problem_label.setVisible(problem is not None)
        self.fresh_button.setVisible(self._damaged)

        self.key_edit.setPlaceholderText("Licence key" if not entries else
                                         "Another licence key (one per model)")
        # "Check now" also frees the place of a key removed while the service
        # could not be reached, so it stays in view until that is done.
        waiting = licence.pending_removals()
        self.check_button.setVisible(bool(entries) or bool(waiting))
        self.remove_button.setVisible(bool(entries))
        self.waiting_label.setText(
            "" if not waiting else
            ("A key removed from this computer still holds its place at the licence service, "
             "which could not be reached. It is freed by itself the next time QGIS starts "
             "with internet access; 'Check now' does it at once." if waiting == 1 else
             f"{waiting} keys removed from this computer still hold their place at the licence "
             "service, which could not be reached. They are freed by themselves the next time "
             "QGIS starts with internet access; 'Check now' does it at once."))
        self.waiting_label.setVisible(bool(waiting))
        self._update_controls()
        self._fit()

    def _on_file_read(self):
        """In the QGIS window: the licence file, held by another program when
        the window read it, was read again. The window shows it now."""
        try:
            self._show_state()
        except RuntimeError:
            _LOG.debug("The licence window no longer exists", exc_info=True)

    def _manage(self):
        url = licence_config.manage_url()
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _selection_changed(self, *_args):
        self._update_controls()

    def is_busy(self) -> bool:
        """True while a request of this window is under way."""
        return self._task is not None

    def _update_controls(self):
        """The buttons that start a request are greyed out while one is under
        way, and while the licence file is damaged (every change is refused
        until it is put aside). Closing the window is always possible."""
        idle = self._task is None
        usable = idle and not self._damaged
        self.key_edit.setEnabled(usable)
        self.activate_button.setEnabled(usable)
        self.free_button.setEnabled(usable)
        self.check_button.setEnabled(usable)
        self.remove_button.setEnabled(usable and self.selected_key() is not None)
        self.fresh_button.setEnabled(idle)

    def _set_busy(self, doing):
        """Show (or end, with "") the request under way."""
        self.busy_label.setText(doing)
        self.busy_label.setVisible(bool(doing))
        self.busy_bar.setVisible(bool(doing))
        self._update_controls()
        self._fit()
        self.busy_changed.emit(bool(doing))

    def _start(self, call, done, doing) -> bool:
        """Run ``call`` (one request to the licence service, with what it
        writes to the licence file) in a task, away from the QGIS window,
        then ``done(error text, result)`` in the QGIS window: ``error text``
        is "" when fine, and the code of a refusal is kept in
        ``_error_code``. ``doing`` is shown meanwhile. Returns False when a
        request is already under way or QGIS did not take the task."""
        if self._task is not None:
            return False
        self._error_code = ""
        task = _RequestTask(f"Licence of the members' models: {doing}", call)
        task.done = lambda finished, _done=done: self._finished(finished, _done)
        self._task = task
        _TASKS.add(task)
        self._set_busy(doing)
        if not QgsApplication.taskManager().addTask(task):
            _TASKS.discard(task)
            task.done = None
            self._task = None
            self._set_busy("")
            self._say("QGIS did not start the request. Nothing was changed. Try again.")
            return False
        return True

    def _finished(self, task, done):
        """In the QGIS window, when the task of a request ended."""
        if self._task is task:
            self._task = None
        error = ""
        self._request_stopped = task.stopped()
        if not task.ran:
            self._error_code = "cancelled"
            error = "The request was not sent: QGIS cancelled it. Nothing was changed. Try again."
        elif isinstance(task.error, licence.LicenceCancelled):
            # Stopped while it waited for the licence service (QGIS was asked
            # to close and to cancel its tasks). Said for the case where QGIS
            # stays open after all.
            self._error_code = "cancelled"
            error = ("QGIS cancelled the request before the licence service answered. Nothing "
                     "was written on this computer. Try again.")
        elif isinstance(task.error, licence.LicenceError):
            self._error_code = task.error.code
            error = str(task.error)
        elif isinstance(task.error, OSError):
            # Said here, never a Python error window: every write of the
            # licence file that can fail is meant to be a LicenceError.
            self._error_code = "not_saved"
            error = (f"The licence file of this computer could not be read or written "
                     f"({task.error}). Check that the folder {licence.state_path().parent} "
                     "can be written, then try again.")
        elif task.error is not None:
            _LOG.error("A licence request failed", exc_info=task.error)
            self._error_code = "failed"
            error = (f"The request failed in an unexpected way ({type(task.error).__name__}: "
                     f"{task.error}). The state shown here is the one on this computer now.")
        self._set_busy("")
        done(error, task.result)
        if self._task is None and not self.isVisible():
            # Closed meanwhile: the answer is not lost, the plugin shows it.
            self.reported.emit(self.message.text(), bool(error))

    def detach(self):
        """The plugin is being unloaded: a request under way goes on and
        writes its answer to the licence file, but no longer answers here."""
        task, self._task = self._task, None
        if task is not None:
            task.done = None

    @staticmethod
    def _contact():
        return str(getattr(licence_config, "SUPPORT_CONTACT", "") or "").strip()

    def _support_line(self):
        """Said under a refusal for too many computers: a computer that no
        longer has the key cannot remove it, so the button frees them all."""
        line = ("If a computer that had this key no longer has it (reinstalled, replaced or "
                f"lost), '{self.free_button.text()}' below frees the places of every computer "
                "that has the key.")
        if self._contact():
            line += f" If that is not possible, write to {self._contact()}."
        return line

    def _key_edited(self, text):
        """The button that frees places acts on the key that was refused: gone
        as soon as another key is in the field."""
        if self._full_key is not None and str(text).strip() != self._full_key:
            self._full_key = None
            self.free_button.hide()

    def _activate(self):
        key = self.key_edit.text().strip()
        if not key:
            self._say("Enter the licence key.")      # nothing to ask the service
            return
        self._activate_key(key)

    def _activate_key(self, key, before=""):
        """Activate ``key``; ``before`` is said first (what was just done)."""
        def done(error, entry):
            full = bool(error) and self._error_code == "limit_reached"
            if full:
                error = f"{error}\n{self._support_line()}"
            self._full_key = key if full else None
            self.free_button.setVisible(full)
            if not error:
                self.key_edit.clear()
            said = error or "The key is activated on this computer."
            former = [] if error else list((entry or {}).get("replaced_keys") or [])
            if len(former) == 1:
                # The store replaced a key by this one: the former key is of
                # no use any more and left this computer with the activation.
                said += (f" The former key {licence.mask(former[0])}, which it replaces in the "
                         "store, was removed from this computer.")
            elif former:
                said += (" The former keys " + ", ".join(licence.mask(item) for item in former)
                         + ", which it replaces in the store, were removed from this computer.")
            unclear = [] if error else list((entry or {}).get("unclear_replaced") or [])
            if unclear:
                # The service named the former key by its last characters only,
                # and several keys of this computer end with them: none is
                # removed rather than the wrong one.
                said += (f" The licence service says that it replaces the key shown as "
                         f"{', '.join(unclear)}, but several keys of this computer end the same "
                         "way, so none of them was removed. Press 'Check now': the former key is "
                         "then marked as replaced, and 'Remove this key from this computer' "
                         "removes it.")
            self._say(f"{before}\n{said}" if before else said)
            self._show_state(select=None if error else key)
            if not error or before:
                # Also after places were freed just before (``before``): this
                # computer's own entries of the key may be gone.
                self.changed.emit()

        if not self._start(lambda: licence.activate(key), done,
                           "Asking the licence service to activate the key..."):
            if before and self._task is None:
                self._say(before)

    def _confirm_free(self, key) -> bool:
        """Ask before the places of every computer that has ``key`` are freed."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Free the places of a licence key")
        box.setText(f"Free the places of every computer that has the key {licence.mask(key)}?")
        contact = self._contact()
        box.setInformativeText(
            "Every computer that has this key will have to activate it again. The key is "
            "then activated on this computer at once. "
            "This can be done twice a year (at most twice in any 365 days)."
            + (f" If it is not possible, write to {contact}." if contact else ""))
        free = box.addButton("Free the places", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is free

    def _free_places(self):
        key = self._full_key
        if not key or self._task is not None:
            return
        if not self._confirm_free(key):
            self._say("Nothing was freed.")
            return

        def done(error, result):
            if error:
                if self._error_code == "free_limit" and self._contact():
                    error += f" If you need it sooner, write to {self._contact()}."
                self._say(error)
                self._show_state()
                return
            freed = result["freed"]
            left = result.get("frees_left")
            if freed:
                said = (f"{freed} place of this key was freed." if freed == 1 else
                        f"{freed} places of this key were freed.")
                if left == 0:
                    said += (" Freeing the places of this key is not possible again for now (at "
                             "most twice in any 365 days).")
                elif left == 1:
                    said += (" Freeing the places of this key is possible once more for now (at "
                             "most twice in any 365 days).")
            else:
                said = ("No computer held a place for this key: nothing was freed, and nothing "
                        "was counted.")
            self._full_key = None
            self.free_button.hide()
            self._activate_key(key, before=said)

        self._start(lambda: licence.free_places(key), done,
                    "Asking the licence service to free the places of the key...")

    def _check(self):
        def done(error, _entries):
            # Never "checked" for a request that did not reach the service, or
            # that left a removed key with its place (the error says which).
            self._say(error or "Checked just now.")
            self._show_state()
            self.changed.emit()

        self._start(lambda: licence.refresh(force=True), done,
                    "Asking the licence service about the keys of this computer...")

    def _confirm_fresh(self, path) -> bool:
        """Ask before the damaged licence file is put aside."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Start again with an empty licence file")
        box.setText("Put the damaged licence file aside and start again with an empty one?")
        box.setInformativeText(
            f"The damaged file ({path}) is kept in the same folder under another name: "
            "nothing is deleted. The keys it held are no longer on this computer and must be "
            "entered again. The places they held at the licence service stay taken: if a key "
            "is then refused because all its places are taken, 'Free the places of my other "
            "computers' frees them.")
        start = box.addButton("Start again", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is start

    def _start_fresh(self):
        if self._task is not None:
            return
        problem = licence.storage_problem()
        if problem is None or problem["kind"] != "damaged":
            self._show_state()
            return
        if not self._confirm_fresh(problem["path"]):
            self._say("Nothing was changed: the damaged licence file is still in place.")
            return

        def done(error, kept):
            self._say(error or
                      f"The damaged licence file was put aside and is kept as {kept}. There is "
                      "no key on this computer now: enter each key again.")
            self._show_state()
            self.changed.emit()

        self._start(licence.start_fresh, done, "Putting the damaged licence file aside...")

    def _confirm_removal(self, entry) -> bool:
        """Ask before a key leaves this computer, naming the key and what it unlocks."""
        unlocked = self._unlocked_by(entry)
        names = licence.covered_names(entry, short=True)
        locked = (f"The {' and the '.join(names)} will be locked on this computer. "
                  if names else "")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Remove a licence key")
        box.setText(f"Remove the key {licence.mask(entry['key'])} ({unlocked}) from this computer?")
        box.setInformativeText(
            f"{locked}The key itself stays valid: it can be activated again here or on "
            "another computer. Other keys of this computer are not touched.")
        remove = box.addButton("Remove", QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton("Keep", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.setEscapeButton(keep)
        box.exec()
        return box.clickedButton() is remove

    def _remove(self):
        key = self.selected_key()
        entry = self._entry_of(key) if key is not None else None
        if entry is None or self._task is not None:
            return
        if not self._confirm_removal(entry):
            self._say("Nothing was removed.")
            return
        unlocked = self._unlocked_by(entry)

        def done(error, freed):
            removed = f"The key {licence.mask(key)} ({unlocked}) was removed from this computer."
            if error:
                # Nothing is said removed or freed that is not: the error says
                # what was left as it was (a licence file that cannot be written
                # removes nothing and frees nothing).
                self._say(error)
            elif freed:
                self._say(removed + " It can be activated again here or on another computer.")
            elif self._request_stopped:
                # The key is off this computer, and the request to the service
                # was stopped with its task. The line under the message says
                # how the place is freed.
                self._say(removed + " QGIS cancelled the request before the licence service "
                          "answered, so this computer's place for the key is not free yet.")
            else:
                # Never said to be free when it is not: the service did not confirm.
                # The line under the message says how the place is freed.
                self._say(
                    removed + " The licence service did not free this computer's place for "
                    "the key (it could not be reached, or it refused), so the place is not "
                    "free yet.")
            self._show_state()
            self.changed.emit()

        self._start(lambda: licence.deactivate(key), done,
                    "Removing the key and asking the licence service to free its place...")
