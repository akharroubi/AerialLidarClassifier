"""Processing provider for Aerial LiDAR Classifier.

Registers the plugin's algorithms with the QGIS Processing framework so
they are available from the Toolbox, the Graphical Modeler and the
qgis_process command-line interface.
"""

import os

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from ..config import PLUGIN_NAME, PLUGIN_VERSION
from .classify_algorithm import ClassifyLidarAlgorithm, ClassifyPointCloudAlgorithm
from .buildings3d_algorithm import Buildings3DAlgorithm
from .footprints_algorithm import BuildingFootprintsAlgorithm
from .forest_algorithm import ForestInventoryAlgorithm
from .polygon_class_algorithm import ClassFromPolygonsAlgorithm
from .powerline_algorithm import PowerLineClearanceAlgorithm
from .profiles_algorithm import ProfilesAlgorithm
from .treeseg_algorithm import TreeSegmentationAlgorithm
from .woodleaf_algorithm import WoodLeafSeparationAlgorithm


class AerialLidarProvider(QgsProcessingProvider):
    """QGIS Processing provider for the plugin."""

    ID = "aeriallidar"

    def __init__(self):
        super().__init__()

    def loadAlgorithms(self):  # noqa: N802 - QGIS API
        self.addAlgorithm(ClassifyPointCloudAlgorithm())
        self.addAlgorithm(BuildingFootprintsAlgorithm())
        self.addAlgorithm(ClassFromPolygonsAlgorithm())
        self.addAlgorithm(Buildings3DAlgorithm())
        self.addAlgorithm(ForestInventoryAlgorithm())
        self.addAlgorithm(WoodLeafSeparationAlgorithm())
        self.addAlgorithm(ProfilesAlgorithm())
        self.addAlgorithm(TreeSegmentationAlgorithm())
        self.addAlgorithm(PowerLineClearanceAlgorithm())
        # 1.0 to 1.2 interface (deprecated: hidden from the Toolbox, still runs).
        self.addAlgorithm(ClassifyLidarAlgorithm())

    def id(self) -> str:
        return self.ID

    def name(self) -> str:
        return PLUGIN_NAME

    def longName(self) -> str:  # noqa: N802
        return f"{PLUGIN_NAME} (v{PLUGIN_VERSION})"

    def icon(self) -> QIcon:
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "icon.png"
        )
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        return super().icon()
