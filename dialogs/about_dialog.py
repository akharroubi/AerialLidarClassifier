"""About dialog for the Aerial LiDAR Classifier plugin."""

from pathlib import Path

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QPushButton, QScrollArea, QTextBrowser, QVBoxLayout, QWidget,
)

from ..config import PLUGIN_NAME, PLUGIN_VERSION
from ..core.credits import CREDITS
from ..gui import theme


REPO_URL = "https://github.com/akharroubi/AerialLidarClassifier"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
LICENSE_SA_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
# The terms of the members' models are those of the version in use: the
# link names the release tag of this version (the main branch may carry
# the terms of another version, or none), and the copy shipped in the
# plugin folder is shown by the button below, without internet.
MEMBERS_LICENCE_FILE = "MEMBERS_MODELS_LICENCE.md"
MEMBERS_LICENCE_URL = f"{REPO_URL}/blob/v{PLUGIN_VERSION}/{MEMBERS_LICENCE_FILE}"


def members_licence_path() -> Path:
    """The licence of the members' models shipped with this version of the
    plugin (next to metadata.txt)."""
    return Path(__file__).resolve().parent.parent / MEMBERS_LICENCE_FILE


class MembersLicenceDialog(QDialog):
    """The licence of the members' models as shipped with this version."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Licence of the members' models (version {PLUGIN_VERSION})")
        self.setMinimumSize(560, 520)
        layout = QVBoxLayout(self)
        path = members_licence_path()
        self.note = QLabel(f"The terms shipped with version {PLUGIN_VERSION} of the plugin: {path}")
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.note)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            text = ""
            self.note.setText(
                f"The licence file shipped with the plugin could not be read ({error}). "
                f"The same terms are published at {MEMBERS_LICENCE_URL}")
        self.found = bool(text)
        try:
            self.view.setMarkdown(text)
        except AttributeError:                  # Qt before 5.14
            self.view.setPlainText(text)
        layout.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)


class AboutDialog(QDialog):
    """About / credits dialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {PLUGIN_NAME}")
        self.setMinimumSize(520, 520)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)

        body = QWidget()
        scroll.setWidget(body)

        layout = QVBoxLayout(body)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        # Title
        title = QLabel(PLUGIN_NAME)
        font = title.font()
        font.setPointSize(16)
        font.setBold(True)
        title.setFont(font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        version = QLabel(f"Version {PLUGIN_VERSION}")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(version)

        layout.addSpacing(8)

        # Description
        desc = QLabel(
            "Semantic segmentation of airborne, mobile mapping, railway and "
            "power line LiDAR (LAS / LAZ / COPC) with deep-learning models, written to "
            "the LAS classification field.\n\n"
            "Free classifiers: Airborne and Mobile mapping, for NVIDIA GPUs. "
            "Without a compatible NVIDIA GPU the "
            "Airborne classifier runs its standard engine (GPU or CPU). "
            "Mobile mapping (nine classes) has editable codes.\n\n"
            "The Railway and Power lines classifiers are members' models: "
            "each is unlocked by a licence key (Plugins > LiDAR AI Classifier "
            "> Licence of the members' models)."
        )
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(desc)

        from ..widgets.cohort_card import CohortCard
        layout.addWidget(CohortCard(placement="about", dismissible=False, parent=body))

        layout.addSpacing(12)

        # Model blocks, from the registry so they never go stale.
        from ..core.registry import MODELS
        for spec in MODELS:
            model_block = QLabel(
                "<div style='text-align:center;'>"
                f"<b>{spec.display_name}</b><br>"
                f"{spec.attribution}<br>"
                f"<small>{spec.licence}</small>"
                "</div>"
            )
            model_block.setWordWrap(True)
            model_block.setOpenExternalLinks(True)
            theme.set_links(model_block)
            model_block.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextBrowserInteraction
            )
            layout.addWidget(model_block)
            layout.addSpacing(6)

        # License
        license_lbl = QLabel(
            "<small>The weights of the free classifiers (Airborne, Mobile mapping) "
            f'are licensed under <a href="{LICENSE_URL}">'
            "Creative Commons Attribution-NonCommercial 4.0 International "
            "(CC BY-NC 4.0)</a>; the Airborne standard engine uses third-party "
            "weights, distributed unchanged (see the credits below). The Railway and "
            "Power lines weights come with a licence key, under the "
            f'<a href="{MEMBERS_LICENCE_URL}">licence of the members\' models</a> '
            f"of version {PLUGIN_VERSION} "
            "(commercial use included, no redistribution); the Railway file once "
            f'published with version 1.3 also stays under <a href="{LICENSE_SA_URL}">'
            "CC BY-NC-SA 4.0</a>. The Forest inventory tool runs the forest engine, a "
            "separate download with its own terms: its tree segmentation program and "
            "tree model are for non-commercial use only (parts under CC BY-NC 4.0; see "
            "the credits below). The wood and leaf model of the Wood and leaf separation "
            "tool is not part of the plugin: it is downloaded at the first run of the "
            "tool, for non-commercial use only. Its authors publish its weights without a "
            "licence statement, and all rights in it stay with them (see the credits "
            "below).</small>"
        )
        license_lbl.setWordWrap(True)
        license_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        license_lbl.setOpenExternalLinks(True)
        theme.set_links(license_lbl)
        layout.addWidget(license_lbl)

        # The terms that came with this version, readable without internet.
        terms_row = QHBoxLayout()
        terms_row.addStretch(1)
        self.terms_button = QPushButton("Read the licence of the members' models")
        self.terms_button.setAutoDefault(False)
        self.terms_button.setToolTip(
            f"Shows the terms shipped with version {PLUGIN_VERSION} of the plugin "
            f"({MEMBERS_LICENCE_FILE} in the plugin folder). No internet is needed.")
        self.terms_button.clicked.connect(self._show_members_licence)
        terms_row.addWidget(self.terms_button)
        terms_row.addStretch(1)
        layout.addLayout(terms_row)

        layout.addSpacing(8)

        # The works the plugin builds on: named here, with their authors,
        # and not in the model blocks above.
        credits_title = QLabel("<div style='text-align:center;'><b>Built on the work of</b></div>")
        credits_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(credits_title)
        self.credit_blocks = []
        for title, credit, url in CREDITS:
            credit_block = QLabel(
                "<div style='text-align:center;'>"
                f"<b>{title}</b><br>"
                f"<small>{credit}</small><br>"
                f'<a href="{url}">{url}</a>'
                "</div>"
            )
            credit_block.setWordWrap(True)
            credit_block.setOpenExternalLinks(True)
            theme.set_links(credit_block)
            credit_block.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextBrowserInteraction
            )
            layout.addWidget(credit_block)
            layout.addSpacing(6)
            self.credit_blocks.append(credit_block)

        layout.addSpacing(8)

        # Plugin credit
        plugin_block = QLabel(
            "<div style='text-align:center;'>"
            "<b>QGIS plugin</b><br>"
            "Abderrazzaq Kharroubi<br>"
            "GeoScITY Lab - University of Liege<br>"
            f'<a href="{REPO_URL}">{REPO_URL}</a><br>'
            "<small>Plugin code: GPL-3.0-or-later</small>"
            "</div>"
        )
        plugin_block.setWordWrap(True)
        plugin_block.setAlignment(Qt.AlignmentFlag.AlignCenter)
        plugin_block.setOpenExternalLinks(True)
        theme.set_links(plugin_block)
        layout.addWidget(plugin_block)

        # Commercial use: the free weights are non-commercial, the members'
        # models include it.
        commercial = QLabel(
            "<div style='text-align:center;'>"
            "<small>The weights of the free classifiers are for non-commercial "
            "use; classifying LiDAR data for commercial purposes with them "
            "requires a separate licence from the model authors. A licence key "
            "of the Railway or Power lines classifier includes commercial use "
            "of that model.</small>"
            "</div>"
        )
        commercial.setWordWrap(True)
        commercial.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(commercial)

        layout.addStretch()

        # Close button (lives outside the scroll area)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        outer.addWidget(close)

    def _show_members_licence(self):
        MembersLicenceDialog(self).exec()
