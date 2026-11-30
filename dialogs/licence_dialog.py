"""The licences of the members' models: add a key, see the keys, remove one.

Opened from the lock screen of a members' classifier ("I have a licence
key") and from the plugin menu. Each members' model has its own key, so
the dialog lists the keys on this computer with what each unlocks. Every
button does its requests to the licence service and shows the answer in
the dialog; nothing is activated, checked or removed without a click.
"""
import time

from qgis.PyQt.QtCore import Qt, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QVBoxLayout,
)

from ..core import licence_config
from ..utils import licence

_KEY_ROLE = Qt.ItemDataRole.UserRole


class LicenceDialog(QDialog):
    """``changed`` is emitted after the state on this computer changed."""

    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Licence of the members' models")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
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

        self.covered_label = QLabel("")
        self.covered_label.setWordWrap(True)
        layout.addWidget(self.covered_label)

        # Said when the licence service holds a newer model than this plugin carries.
        self.updates_label = QLabel("")
        self.updates_label.setWordWrap(True)
        layout.addWidget(self.updates_label)

        # One row per key on this computer; shown when there is more than one.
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
        add_row.addWidget(self.key_edit, 1)
        self.activate_button = QPushButton("Activate")
        self.activate_button.setAutoDefault(False)
        self.activate_button.clicked.connect(self._activate)
        add_row.addWidget(self.activate_button)
        layout.addLayout(add_row)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)

        row = QHBoxLayout()
        self.check_button = QPushButton("Check now")
        self.check_button.setAutoDefault(False)
        self.check_button.setToolTip("Ask the licence service about the keys of this computer now.")
        self.check_button.clicked.connect(self._check)
        row.addWidget(self.check_button)
        self.remove_button = QPushButton("Remove from this computer")
        self.remove_button.setAutoDefault(False)
        self.remove_button.setToolTip(
            "Frees this computer's place for the key, so that the key can be activated on "
            "another computer. The models already downloaded stay on disk but are locked.")
        self.remove_button.clicked.connect(self._remove)
        row.addWidget(self.remove_button)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)

        # Leaving must be as easy as joining: the way to the subscription is
        # in plain view, with what happens when it is cancelled.
        manage_row = QHBoxLayout()
        self.manage_button = QPushButton(licence_config.MANAGE_BUTTON + " ↗")
        self.manage_button.setAutoDefault(False)
        self.manage_button.setToolTip(
            "Opens the customer page of the store in your browser: invoices, payment method, "
            "and cancelling the subscription.")
        self.manage_button.clicked.connect(self._manage)
        manage_row.addWidget(self.manage_button)
        manage_row.addStretch(1)
        layout.addLayout(manage_row)
        self.manage_note = QLabel(
            "You can cancel at any time. The licence then stays valid until the end of the "
            "period already paid, and nothing more is charged.")
        self.manage_note.setWordWrap(True)
        layout.addWidget(self.manage_note)

        note = QLabel(
            "After the key is activated, the licence works for a year without internet. Sent "
            "to the licence service: the key (with the proof of its activation), a random "
            "label for this installation and the name of the model to download. Nothing else.")
        note.setWordWrap(True)
        small = note.font()
        small.setPointSizeF(max(7.0, small.pointSizeF() * 0.9))
        note.setFont(small)
        layout.addWidget(note)
        self._show_state()

    # ------------------------------------------------------------------
    def selected_key(self):
        """The key the buttons act on: the selected row, or the only key."""
        item = self.keys_list.currentItem()
        if item is not None:
            return item.data(_KEY_ROLE)
        entries = licence.licences()
        return entries[0]["key"] if len(entries) == 1 else None

    @staticmethod
    def _row_text(entry):
        """Two short lines for one key: the key (shortened) and its model, then its state."""
        covers = ", ".join(licence.covered_names(entry, short=True)) or "nothing in this version"
        kind, sentence = licence.describe_entry(entry)
        if kind == "active":
            end = entry.get("expires_at")
            sentence = "Active" + (time.strftime(", valid until %d %B %Y", time.localtime(float(end)))
                                   if end is not None else "")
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
        self.keys_list.setVisible(len(entries) > 1)

        self.key_edit.setPlaceholderText("Licence key" if not entries else
                                         "Another licence key (one per model)")
        self.check_button.setVisible(bool(entries))
        self.remove_button.setVisible(bool(entries))
        self._selection_changed()

    def _manage(self):
        url = licence_config.manage_url()
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _selection_changed(self, *_args):
        self.remove_button.setEnabled(self.selected_key() is not None)

    def _busy(self, call):
        """Run one request with the wait cursor; returns the error text ("" when fine)."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            call()
            return ""
        except licence.LicenceError as exc:
            return str(exc)
        finally:
            QApplication.restoreOverrideCursor()

    def _activate(self):
        key = self.key_edit.text().strip()
        error = self._busy(lambda: licence.activate(key))
        if not error:
            self.key_edit.clear()
        self.message.setText(error or "The key is activated on this computer.")
        self._show_state(select=None if error else key)
        if not error:
            self.changed.emit()

    def _check(self):
        error = self._busy(lambda: licence.refresh(force=True))
        self.message.setText(error or "Checked just now.")
        self._show_state()
        self.changed.emit()

    def _remove(self):
        key = self.selected_key()
        if key is None:
            return
        error = self._busy(lambda: licence.deactivate(key))
        self.message.setText(error or "The key was removed from this computer.")
        self._show_state()
        self.changed.emit()
