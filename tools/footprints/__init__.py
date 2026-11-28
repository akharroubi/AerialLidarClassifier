"""Building footprint vectorisation from classified airborne LiDAR.

Part of the LiDAR AI Classifier plugin. It runs in the plugin's tools
environment as a separate program (processing/footprints_algorithm.py):

    python -m footprints.cli extract INPUT.laz -o OUT_FOLDER --scheme asprs

Stages: ingest -> cleaning -> instance segmentation -> roof planes and
splitting -> alpha boundary -> regularization -> edge compensation -> wall
footprint -> attributes and review flags -> output.
"""

__version__ = "1.3.5"

from .config import Params, CLASS_SCHEMES  # noqa: F401
