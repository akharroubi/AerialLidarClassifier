"""Dependency installation dock widget for Aerial LiDAR Classifier QGIS Plugin.

Provides a user-facing panel for installing AI dependencies on first use.
Shows GPU detection info, progress bars, and status messages during
the installation process.
"""

import os
import platform
import sys

from ..config import PLUGIN_NAME
from ..widgets.panel_messages import WrappedText

from qgis.PyQt.QtCore import QEvent, QSize, QThread, Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QCheckBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStyle,
    QVBoxLayout,
    QWidget,
)


INSTALL_LABEL = "Install Dependencies"
REINSTALL_LABEL = "Reinstall Dependencies"
COMPLETE_LABEL = "Add missing packages"


def setup_state() -> str:
    """What the Setup panel offers for the environment on disk (files only,
    nothing is started, safe on the GUI thread):

    - ``"complete"``: a current environment that lacks packages this release
      adds; the panel offers to add them (``COMPLETE_LABEL``);
    - ``"older"``: an environment an older version of the plugin set up (no
      install marker, as 1.0.0 left it, or a marker of an older install
      schema): it is installed again (``REINSTALL_LABEL``);
    - ``"incomplete"``: an environment of this version whose main packages
      are missing (an interrupted setup, files removed): installed again;
    - ``"ready"``: everything is installed. Installing again removes it first:
      the panel says so and asks (``REINSTALL_LABEL``);
    - ``"install"``: nothing usable is installed yet (``INSTALL_LABEL``).

    The same conditions as ``venv_manager.get_venv_status``, so the panel and
    the messages that send the user to it name the same button.
    """
    try:
        from ..utils import venv_manager as vm
        if vm.venv_completion_pending():
            return "complete"
        if not vm.venv_exists():
            return "install"
        marker = vm._read_install_marker()
        if marker is None and vm.setup_was_interrupted():
            return "incomplete"
        if marker is None or marker.get("install_schema_version") != vm._INSTALL_SCHEMA_VERSION:
            return "older"
        present, _why = vm._quick_check_packages()
        return "ready" if present else "incomplete"
    except Exception:
        return "install"


def setup_button_label(state: str = None) -> str:
    """The name of the button the Setup panel shows for ``state`` (the
    environment on disk when None)."""
    state = setup_state() if state is None else state
    if state == "complete":
        return COMPLETE_LABEL
    if state in ("older", "incomplete", "ready"):
        return REINSTALL_LABEL
    return INSTALL_LABEL


def _weights_download_text() -> str:
    """The size of the weights Setup downloads on this computer: the models
    that are unlocked here, on the CPU and with an NVIDIA GPU. A members'
    model counts only when a licence key unlocks it."""
    try:
        from ..core.registry import MODELS, model_locked
        wanted = [spec for spec in MODELS if not model_locked(spec.id)]

        def size(device):
            total = sum(spec.weights_size_mb for spec in wanted if spec.supports_device(device))
            return f"about {max(10, int(round(total / 10.0) * 10))} MB"
        members = any(getattr(spec, "licensed", False) for spec in wanted)
        text = f"{size('cpu')}, or {size('cuda')} with an NVIDIA GPU"
        return text + (", with the members' models unlocked on this computer" if members else "")
    except Exception:
        return "about 20 MB, or more with an NVIDIA GPU"


def _first_install_text() -> str:
    return (
        f"{PLUGIN_NAME} needs to install its AI "
        "dependencies before you can run it.\n\n"
        "This is a one-time setup, with nothing to configure. It will:\n"
        "  \u2022 Download a Python runtime (~50 MB)\n"
        "  \u2022 Download a fast package installer (~15 MB)\n"
        "  \u2022 Install PyTorch + LiDAR packages "
        "(~1\u20133 GB depending on CUDA)\n"
        f"  \u2022 Download the model weights ({_weights_download_text()})\n\n"
        "QGIS stays usable while it runs (usually 5 to 15 minutes)."
    )


def _ready_text() -> str:
    """The welcome text over an environment that is complete."""
    return (
        "The AI dependencies are installed and complete on this computer: there is "
        "nothing to do here.\n\n"
        f"If a classifier does not run although this panel says so, {REINSTALL_LABEL} "
        "sets them up from scratch. It removes the present installation first, then "
        "downloads and installs it again (about 1\u20133 GB, usually 5 to 15 minutes). Until "
        "that has finished, the classifiers cannot run.\n\n"
        "Your settings and the model weights already downloaded are kept."
    )


def _confirm_reinstall(parent) -> bool:
    """Ask before an installation that works is removed (it is removed before
    the download, so a download that fails leaves none)."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(REINSTALL_LABEL)
    box.setText("The AI dependencies are installed and complete. Remove them and install "
                "them again?")
    box.setInformativeText(
        "The present installation is removed first, then about 1 to 3 GB are downloaded and "
        "installed. If the download fails or is cancelled, no classifier runs on this "
        "computer until an installation has succeeded.")
    again = box.addButton("Remove and reinstall", QMessageBox.ButtonRole.DestructiveRole)
    keep = box.addButton("Keep the installation", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(keep)
    box.setEscapeButton(keep)
    box.exec()
    return box.clickedButton() is again


def _install_again_text(state: str) -> str:
    """The welcome text for an environment that has to be installed again."""
    if state == "older":
        why = (
            f"The AI dependencies on this computer were installed by an older "
            f"version of {PLUGIN_NAME}. This version cannot use them: they have "
            "to be installed again, once.")
    else:
        why = (
            "The AI dependencies on this computer are incomplete (a setup was "
            "interrupted, or some of their files were removed). They have to be "
            "installed again.")
    return (
        f"{why}\n\n"
        f"Click {REINSTALL_LABEL}: it removes the old environment and installs the "
        "current one, with nothing to configure. It will:\n"
        "  \u2022 Install PyTorch + LiDAR packages "
        "(~1\u20133 GB depending on CUDA)\n"
        "  \u2022 Download the Python runtime and the package installer if "
        "they are missing\n"
        "  \u2022 Download the model weights that are missing\n\n"
        "Your settings and the model weights already downloaded are kept. "
        "QGIS stays usable while it runs (usually 5 to 15 minutes)."
    )


class _GpuProbe(QThread):
    """detect_nvidia_gpu() off the GUI thread: nvidia-smi can take up to
    20 s to answer (a laptop GPU waking up). Its result is cached, so the
    install that follows does not ask again."""

    detected = pyqtSignal(bool, object)

    def run(self):
        try:
            from ..utils.venv_manager import detect_nvidia_gpu
            has_gpu, gpu_info = detect_nvidia_gpu()
        except Exception:
            has_gpu, gpu_info = False, {}
        self.detected.emit(bool(has_gpu), dict(gpu_info or {}))


class _SetupScroll(QScrollArea):
    """The content of the Setup panel, scrolled when the panel is lower than
    it. A panel can be much lower than its text needs (a narrow dock in a
    small QGIS window, after a failed setup that adds a long message): the
    rest is reached by scrolling instead of being cut. QScrollArea gives the
    content the height its wrapped lines need at the width it is given.

    It is never narrower than the content needs, with the room of the
    vertical scroll bar kept, so no line is cut on the side when the bar
    appears."""

    def __init__(self, content):
        super().__init__()
        self.setObjectName("setupScroll")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setWidget(content)

    def minimumSizeHint(self):  # noqa: N802 - Qt API
        hint = super().minimumSizeHint()
        content = self.widget()
        if content is None:
            return hint
        bar = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, self)
        width = content.minimumSizeHint().width() + bar + 2 * self.frameWidth()
        return QSize(max(hint.width(), width), hint.height())

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        # A line shown or hidden (the CPU choice, a button) changes the width
        # the content needs: the panel asks again.
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().eventFilter(watched, event)


class DepsInstallDockWidget(QDockWidget):
    """Dock widget for managing dependency installation.

    Signals:
        install_requested: Emitted when user clicks Install Dependencies.
        cancel_requested: Emitted when user clicks Cancel.
    """

    install_requested = pyqtSignal()
    cancel_requested = pyqtSignal()

    def __init__(self, parent=None):
        """Initialize the dock widget.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(f"{PLUGIN_NAME} - Setup", parent)
        self.setObjectName("AerialLidarClassifierDepsInstallDock")
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        # Welcome section (its text and the install button follow the
        # environment on disk: _show_setup_state)
        self.welcome_group = welcome_group = QGroupBox("Welcome")
        welcome_layout = QVBoxLayout(welcome_group)

        self.welcome_text = welcome_text = QLabel(_first_install_text())
        welcome_text.setWordWrap(True)
        welcome_layout.addWidget(welcome_text)

        from ..utils.venv_manager import CACHE_DIR

        _home = os.path.expanduser("~")
        _display = (
            ("~" + CACHE_DIR[len(_home):])
            if CACHE_DIR.startswith(_home)
            else CACHE_DIR
        )
        location_label = QLabel(
            f"<small>Installation location: <code>{_display}</code></small>"
        )
        location_label.setWordWrap(True)
        welcome_layout.addWidget(location_label)

        layout.addWidget(welcome_group)

        # GPU info section
        self.gpu_group = QGroupBox("GPU Detection")
        gpu_layout = QVBoxLayout(self.gpu_group)

        self.gpu_label = QLabel("Detecting GPU...")
        self.gpu_label.setWordWrap(True)
        gpu_layout.addWidget(self.gpu_label)

        layout.addWidget(self.gpu_group)
        self.cpu_only = QCheckBox(
            "Install the CPU version only (Airborne standard engine; the "
            "other models need an NVIDIA GPU)")
        self.cpu_only.setToolTip(
            "Leave unticked on a machine with an NVIDIA GPU. Tick it to "
            "keep the GPU free, or if the GPU installation failed.")
        layout.addWidget(self.cpu_only)

        # Action buttons
        button_layout = QHBoxLayout()

        self.install_button = QPushButton(INSTALL_LABEL)
        self.install_button.setMinimumHeight(36)
        self.install_button.setStyleSheet(
            "QPushButton { font-weight: bold; font-size: 13px; }"
        )
        self.install_button.clicked.connect(self._request_install)
        button_layout.addWidget(self.install_button)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setMinimumHeight(36)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.cancel_button.hide()
        button_layout.addWidget(self.cancel_button)

        layout.addLayout(button_layout)

        # Progress section
        self.progress_frame = QFrame()
        progress_layout = QVBoxLayout(self.progress_frame)
        progress_layout.setContentsMargins(0, 0, 0, 0)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        progress_layout.addWidget(self.progress_bar)

        # The lines of the installer, with addresses and paths longer than a line.
        self.progress_label = WrappedText("", plain=True, selectable=False)
        progress_layout.addWidget(self.progress_label)

        self.progress_frame.hide()
        layout.addWidget(self.progress_frame)

        # Status section
        self.status_label = WrappedText("", plain=True)
        self.status_label.hide()
        layout.addWidget(self.status_label)

        # Reinstall button (shown after errors)
        self.reinstall_button = QPushButton(REINSTALL_LABEL)
        self.reinstall_button.setMinimumHeight(36)
        self.reinstall_button.clicked.connect(self._on_reinstall_clicked)
        self.reinstall_button.hide()
        layout.addWidget(self.reinstall_button)

        # After a failed GPU install: one click to the CPU version, which
        # runs everywhere (Airborne standard engine). Never chosen silently.
        self.cpu_retry_button = QPushButton(
            "Install the CPU version instead (Airborne standard engine)")
        self.cpu_retry_button.setMinimumHeight(32)
        self.cpu_retry_button.setToolTip(
            "Installs PyTorch for the CPU. The NVIDIA GPU models will not be "
            "available; the Airborne classifier runs its standard engine on "
            "the CPU. You can retry the GPU version "
            f"later with Plugins > {PLUGIN_NAME} > Repair "
            "dependencies.")
        self.cpu_retry_button.clicked.connect(self._on_cpu_retry_clicked)
        self.cpu_retry_button.hide()
        layout.addWidget(self.cpu_retry_button)

        # Help links
        help_label = QLabel(
            "<small>"
            "If you encounter issues, please check the "
            '<a href="https://github.com/akharroubi/AerialLidarClassifier">'
            "plugin documentation</a> or report a bug on "
            '<a href="https://github.com/akharroubi/AerialLidarClassifier/issues">'
            "GitHub</a>."
            "</small>")
        help_label.setWordWrap(True)
        help_label.setOpenExternalLinks(True)
        # A link colour that can be read on the theme (gui.theme).
        from ..gui import theme
        theme.set_links(help_label)
        layout.addWidget(help_label)

        layout.addStretch()
        self.scroll = _SetupScroll(container)
        self.setWidget(self.scroll)

        self._show_setup_state()
        # Detect GPU on creation
        self._detect_gpu()

    def _show_setup_state(self):
        """Welcome text and install button for the environment on disk: an
        environment set up by an older version (or left incomplete) is said
        to be installed again, with the button the messages name
        (setup_button_label). A pending completion keeps the text and the
        button show_completion_ui gives it."""
        state = setup_state()
        if state == "complete":
            return
        self._setup_state = state
        title, text = {
            "ready": ("Installed", _ready_text),
            "install": ("Welcome", _first_install_text),
        }.get(state, ("Install again", lambda: _install_again_text(state)))
        self.welcome_group.setTitle(title)
        self.welcome_text.setText(text())
        self.install_button.setText(setup_button_label(state))

    def _detect_gpu(self):
        """Detect the GPU in a background thread and update the GPU info
        label when it answers."""
        from ..utils.thread_lifetime import retain_thread

        self._gpu_detected = False
        self.cpu_only.setVisible(False)
        self.gpu_label.setText("Detecting the GPU...")
        self._gpu_probe = retain_thread(_GpuProbe())
        self._gpu_probe.detected.connect(self._show_gpu)
        self._gpu_probe.start()

    def _show_gpu(self, has_gpu, gpu_info):
        """Update the GPU info label from the detection result."""
        self._gpu_detected = False
        try:
            from ..utils.venv_manager import (
                _select_cuda_index, _spconv_extra_for, _spconv_is_fallback,
                intel_mac_problem, newer_python_text, python_too_new_for_spconv)

            self._gpu_detected = bool(has_gpu)
            # The CPU-only choice only means something next to a GPU (and
            # not when the panel only adds missing packages).
            self.cpu_only.setVisible(
                self._gpu_detected and not getattr(self, "_completion_mode", False))
            if has_gpu:
                name = gpu_info.get("name", "Unknown GPU")
                memory_mb = gpu_info.get("memory_mb")
                memory_str = f" ({memory_mb} MB)" if memory_mb else ""
                cuda_index = _select_cuda_index(gpu_info)
                if cuda_index and python_too_new_for_spconv():
                    models = "The GPU (CUDA) version will be installed. " + newer_python_text()
                elif cuda_index and _spconv_is_fallback(cuda_index):
                    # RTX 50 series (CUDA 12.8 torch): spconv's CUDA 12.6
                    # build, compiled for the GPU by the driver on first use.
                    models = (
                        "The GPU (CUDA) version will be installed: every model "
                        "of the plugin can run on this GPU. On this GPU "
                        "generation the NVIDIA GPU models use spconv's CUDA 12.6 build; "
                        "the NVIDIA driver compiles it for the GPU the first "
                        "time a model runs (10 to 30 s)."
                    )
                elif cuda_index and not _spconv_extra_for(cuda_index):
                    # A CUDA toolkit spconv has no build for at all.
                    models = (
                        "The GPU (CUDA) version will be installed. On this "
                        "GPU generation the Airborne classifier runs with "
                        "its standard engine on the GPU. The other models "
                        "need spconv, which has no build for it yet."
                    )
                else:
                    models = (
                        "The GPU (CUDA) version will be installed: every model "
                        "of the plugin can run on this GPU."
                    )
                self.gpu_label.setText(f"GPU detected: {name}{memory_str}\n{models}")
                self._frame_gpu_group("#4CAF50")
            else:
                if sys.platform == "darwin":
                    machine = platform.machine().lower()
                    if machine in ("arm64", "aarch64"):
                        msg = (
                            "No NVIDIA GPU detected (CUDA not applicable on macOS).\n"
                            "Apple Silicon MPS may still be used at runtime if "
                            "supported by PyTorch/QGIS. CPU fallback is available.")
                    else:
                        msg = "No NVIDIA GPU detected (CUDA unavailable on this system).\n" + (
                            intel_mac_problem()
                            or "CPU mode will be used. MPS is only available on Apple Silicon.")
                else:
                    msg = (
                        "No NVIDIA GPU detected.\n"
                        "The CPU version will be installed: the Airborne classifier "
                        "runs its standard engine on the CPU (slower, but works on "
                        "any computer)."
                    )
                self.gpu_label.setText(msg)
                self._frame_gpu_group("#888")
        except Exception:
            if sys.platform == "darwin":
                self.gpu_label.setText(
                    "Could not detect NVIDIA GPU.\n"
                    "CUDA will not be enabled. Apple Silicon MPS may still be "
                    "used at runtime if available."
                )
            else:
                self.gpu_label.setText(
                    "Could not detect GPU.\nCPU mode will be used.")

    def _request_install(self, _checked=False):
        """The setup starts, once the user has agreed when it removes an
        installation that is complete. False when it does not start."""
        if setup_state() == "ready" and not _confirm_reinstall(self):
            return False
        self.install_requested.emit()
        return True

    def _on_reinstall_clicked(self):
        """Cleanup runs in the background worker, never on the GUI thread."""
        self._request_install()         # the panel then shows the progress

    def _on_cpu_retry_clicked(self):
        ticked = self.cpu_only.isChecked()
        self.cpu_only.setChecked(True)
        if not self._request_install():
            self.cpu_only.setChecked(ticked)

    def show_install_ui(self):
        """Show the install button, hide progress and status."""
        self._completion_mode = False
        # After a cancelled setup the environment on disk may have changed
        # (the old one removed): text and button follow it.
        self._show_setup_state()
        self.install_button.show()
        self.cancel_button.hide()
        self.progress_frame.hide()
        self.status_label.hide()
        self.reinstall_button.hide()
        self.cpu_retry_button.hide()

    def show_completion_ui(self, message: str):
        """The environment is current and only lacks packages this release
        adds (spconv's build for RTX 50 series): offer to add them in place
        instead of a reinstall."""
        self.show_install_ui()
        self._completion_mode = True
        self.install_button.setText("Add missing packages")
        self.cpu_only.setChecked(False)
        self.cpu_only.hide()
        self.status_label.setText(message)
        from ..gui import theme
        theme.clear(self.status_label)
        self.status_label.show()

    def show_progress_ui(self):
        """Show progress bar and cancel button, hide install button."""
        self.install_button.hide()
        self.cancel_button.show()
        self.progress_frame.show()
        self.progress_bar.setValue(0)
        self.progress_label.setText("Starting installation...")
        self.status_label.hide()
        self.reinstall_button.hide()
        self.cpu_retry_button.hide()
        self.cpu_only.setEnabled(False)

    def set_progress(self, percent: int, message: str):
        """Update the progress bar and label.

        Args:
            percent: Progress percentage (0-100).
            message: Status message to display.
        """
        self.progress_bar.setValue(percent)
        self.progress_label.setText(message)

    def set_status(self, ok: bool, message: str):
        """Set the status display.

        Args:
            ok: Whether the status is a success.
            message: The status message to display.
        """
        self.status_label.setText(message)
        self.status_label.show()
        # The green and the red as they can be read on the theme (gui.theme).
        from ..gui import theme
        theme.set_tone(self.status_label, "#4CAF50" if ok else "#F44336", " font-weight: bold;")

    def _frame_gpu_group(self, border=None):
        """A frame around the GPU group, in ``border`` (the last one when
        None). The text colour of the theme is written with it: a widget
        under a style sheet keeps the palette it had when the style sheet was
        applied, so the text would otherwise stay in the colour of the theme
        QGIS had at that moment."""
        from ..gui import theme
        if border is None:
            border = getattr(self, "_gpu_border", None)
            if border is None:
                return
        if not hasattr(self, "_gpu_border"):
            theme.on_change(self._frame_gpu_group)
        self._gpu_border = border
        ink = theme.surface()[0].name()
        style = (f"QGroupBox {{ border: 1px solid {border}; border-radius: 4px; padding: 8px; "
                 f"margin-top: 8px; color: {ink}; }} QGroupBox QLabel {{ color: {ink}; }}")
        if self.gpu_group.styleSheet() != style:
            self.gpu_group.setStyleSheet(style)

    def show_complete_ui(self, success: bool, message: str):
        """Show the completion status.

        Args:
            success: Whether installation was successful.
            message: Completion message.
        """
        self.cancel_button.hide()
        self.cpu_only.setEnabled(True)

        if success:
            self.progress_bar.setValue(100)
            self.progress_label.setText("Installation complete!")
            self.set_status(True, message)
            self.install_button.hide()
            self.reinstall_button.hide()
            self.cpu_retry_button.hide()
        else:
            self.progress_frame.hide()
            self.set_status(False, message)
            self.install_button.hide()
            self.reinstall_button.show()
            cancelled = "cancel" in (message or "").lower()
            self.cpu_retry_button.setVisible(
                not self.cpu_only.isChecked() and not cancelled
                and self._gpu_detected)
