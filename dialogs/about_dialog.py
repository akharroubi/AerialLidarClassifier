"""About dialog for the Aerial LiDAR Classifier plugin."""

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QDialog, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ..config import PLUGIN_NAME, PLUGIN_VERSION


REPO_URL = "https://github.com/akharroubi/AerialLidarClassifier"
TREEAIBOX_URL = "https://github.com/NRCan/TreeAIBox"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
LICENSE_SA_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
# Shipped in the plugin folder too (MEMBERS_MODELS_LICENCE.md).
MEMBERS_LICENCE_URL = f"{REPO_URL}/blob/main/MEMBERS_MODELS_LICENCE.md"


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
            "Free classifiers: Airborne and Mobile mapping, each a LitePT-L "
            "model for NVIDIA GPUs. Without a compatible NVIDIA GPU the "
            "Airborne classifier runs the SegFormer 3D engine (GPU or CPU). "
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

        # Model credit blocks, from the registry so they never go stale.
        from ..core.registry import MODELS
        for spec in MODELS:
            model_block = QLabel(
                "<div style='text-align:center;'>"
                f"<b>{spec.display_name}</b><br>"
                f"{spec.attribution}<br>"
                f"<small>{spec.licence}</small><br>"
                f'<a href="{spec.homepage}">{spec.homepage}</a>'
                "</div>"
            )
            model_block.setWordWrap(True)
            model_block.setOpenExternalLinks(True)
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
            "(CC BY-NC 4.0)</a>; the 3D SegFormer weights are the unchanged "
            f'<a href="{TREEAIBOX_URL}">TreeAIBox</a> release. The Railway and '
            "Power lines weights come with a licence key, under the "
            f'<a href="{MEMBERS_LICENCE_URL}">licence of the members\' models</a> '
            "(commercial use included, no redistribution); the Railway file once "
            f'published with version 1.3 also stays under <a href="{LICENSE_SA_URL}">'
            "CC BY-NC-SA 4.0</a>.</small>"
        )
        license_lbl.setWordWrap(True)
        license_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        license_lbl.setOpenExternalLinks(True)
        layout.addWidget(license_lbl)

        layout.addSpacing(8)

        # Plugin credit
        plugin_block = QLabel(
            "<div style='text-align:center;'>"
            "<b>QGIS plugin</b><br>"
            "Abderrazzaq Kharroubi<br>"
            "GeoScITY Lab - University of Liege<br>"
            f'<a href="{REPO_URL}">{REPO_URL}</a><br>'
            "<small>Plugin code: GPL-3.0</small>"
            "</div>"
        )
        plugin_block.setWordWrap(True)
        plugin_block.setAlignment(Qt.AlignmentFlag.AlignCenter)
        plugin_block.setOpenExternalLinks(True)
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
