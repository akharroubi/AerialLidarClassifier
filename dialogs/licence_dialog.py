"""The licence of the members' models: enter a key, see its state, remove it.

Opened from the lock screen of a members' classifier ("I have a licence
key") and from the plugin menu. Every button does one request to the
licence service and shows its answer in the dialog; nothing is activated,
checked or removed without a click.
"""
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from ..utils import licence


class LicenceDialog(QDialog):
    """``changed`` is emitted after the state on this computer changed."""

    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Licence of the members' models")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)

        intro = QLabel(
            "The Railway and Power lines models are unlocked by a licence key. The key is "
            "checked by the licence service of the plugin author; the models then download "
            "by themselves at their first run.")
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

        self.key_edit = QLineEdit()
        self.key_edit.setPlaceholderText("Licence key")
        self.key_edit.returnPressed.connect(self._activate)
        layout.addWidget(self.key_edit)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)

        row = QHBoxLayout()
        self.activate_button = QPushButton("Activate")
        self.activate_button.setAutoDefault(False)
        self.activate_button.clicked.connect(self._activate)
        row.addWidget(self.activate_button)
        self.check_button = QPushButton("Check now")
        self.check_button.setAutoDefault(False)
        self.check_button.setToolTip("Ask the licence service about this key now.")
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

        note = QLabel(
            "Sent to the licence service: the key, a random label for this installation and "
            "the name of the model to download. Nothing else.")
        note.setWordWrap(True)
        small = note.font()
        small.setPointSizeF(max(7.0, small.pointSizeF() * 0.9))
        note.setFont(small)
        layout.addWidget(note)
        self._show_state()

    # ------------------------------------------------------------------
    def _show_state(self):
        kind, sentence = licence.describe()
        self.state_label.setText(sentence)
        names = licence.covered_names()
        self.covered_label.setText("Unlocks: " + ", ".join(names) + "." if names and kind == "active" else "")
        self.covered_label.setVisible(bool(self.covered_label.text()))
        has_key = kind != "none"
        self.key_edit.setVisible(not has_key or kind == "ended")
        self.activate_button.setVisible(not has_key or kind == "ended")
        self.check_button.setVisible(has_key)
        self.remove_button.setVisible(has_key)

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
        error = self._busy(lambda: licence.activate(self.key_edit.text()))
        if not error:
            self.key_edit.clear()
        self.message.setText(error or "The key is activated on this computer.")
        self._show_state()
        if not error:
            self.changed.emit()

    def _check(self):
        error = self._busy(lambda: licence.refresh(force=True))
        self.message.setText(error or "Checked just now.")
        self._show_state()
        self.changed.emit()

    def _remove(self):
        error = self._busy(licence.deactivate)
        self.message.setText(error or "The licence was removed from this computer.")
        self._show_state()
        self.changed.emit()
