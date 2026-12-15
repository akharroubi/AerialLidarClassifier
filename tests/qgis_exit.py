"""How a QGIS test process ends.

QGIS 4 crashes when the interpreter ends while QgsApplication is still
initialised: an access violation in the Qt bindings after the tests said OK,
with exit status 0 all the same (the same with 1.4.2; Windows records it as
an application error). Closing QGIS first ends the process cleanly.
"""
import sys


def close_qgis():
    """Close QGIS when this process started it. Safe to call twice."""
    sys.stdout.flush()
    sys.stderr.flush()
    core = sys.modules.get("qgis.core")
    if core is not None and core.QgsApplication.instance() is not None:
        core.QgsApplication.exitQgis()


def leave(code=0):
    """Close QGIS, then end the process with ``code`` (handlers registered
    with atexit still run)."""
    close_qgis()
    sys.exit(code)
