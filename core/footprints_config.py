"""Constants of the Building footprints tool.

The extraction code is part of the plugin (tools/footprints, with its
audit, score and worklist tools in tools/footprint_tools). It runs in the
tools environment (utils/tools_env.py), which needs the packages listed
here on top of the base set. This module holds constants only, so the
tests can read it without QGIS.
"""

# The extraction needs Python 3.10 or later (syntax and package versions).
MIN_PYTHON = (3, 10)

# (import name, requirement) added to the tools environment at the first
# run of the tool; prebuilt wheels exist for Windows, Linux and macOS.
PACKAGES = (
    ("scipy", "scipy>=1.10"),
    ("numba", "numba>=0.58"),
    ("networkx", "networkx>=3.0"),
    ("skimage", "scikit-image>=0.21"),
    ("pyproj", "pyproj>=3.5"),
    ("pyogrio", "pyogrio>=0.7"),
    ("geopandas", "geopandas>=0.14"),
)

# The class codes the extraction reads: the ASPRS standard (building 6, ground 2).
SCHEME = "asprs"
BUILDING_CLASS = 6
