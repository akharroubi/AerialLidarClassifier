"""Point cloud layers in a QGIS test process.

QGIS builds the display index of one LAS / LAZ layer at a time and keeps
the layers that wait in a list of its own. A layer deleted while it waits
stays in that list, and QGIS crashes when the index before it ends (seen
on QGIS 3.44 and 4.2); a layer deleted while its own index is built stops
the list. A check therefore lets QGIS finish its indexes before it drops
point cloud layers.
"""
import time


def index_state(layer) -> str:
    """'indexed', 'indexing' or 'waiting' for a LAS / LAZ point cloud
    layer; 'indexed' for every other layer (nothing to wait for)."""
    from qgis.core import QgsPointCloudDataProvider, QgsPointCloudLayer
    if not isinstance(layer, QgsPointCloudLayer) or layer.providerType() != "pdal":
        return "indexed"
    provider = layer.dataProvider()
    if provider is None:
        return "indexed"
    states = getattr(QgsPointCloudDataProvider, "PointCloudIndexGenerationState",
                     QgsPointCloudDataProvider)
    state = provider.indexingState()
    if state == states.Indexed:
        return "indexed"
    return "indexing" if state == states.Indexing else "waiting"


def settle(*layers, seconds=300.0) -> None:
    """Turn the event loop until QGIS has finished the display index of
    every point cloud layer of the project and of ``layers``. A layer
    whose index failed is not waited for: nothing is running any more.
    Raises AssertionError after ``seconds``."""
    from qgis.core import QgsApplication, QgsProject
    from qgis.PyQt.QtCore import QCoreApplication

    def watched():
        return list(QgsProject.instance().mapLayers().values()) + list(layers)

    end = time.monotonic() + seconds
    idle_since = None
    while True:
        QCoreApplication.processEvents()
        states = [index_state(layer) for layer in watched()]
        if all(state == "indexed" for state in states):
            return
        if "indexing" not in states and not QgsApplication.taskManager().activeTasks():
            # Not indexed, and QGIS is building nothing: these failed.
            idle_since = idle_since or time.monotonic()
            if time.monotonic() - idle_since > 1.0:
                return
        else:
            idle_since = None
        if time.monotonic() > end:
            raise AssertionError(
                f"QGIS did not finish the display indexes in {seconds:g} s: "
                + ", ".join(f"{layer.name()} {state}" for layer, state
                            in zip(watched(), states) if state != "indexed"))
        time.sleep(0.02)


def clear_project() -> None:
    """Empty the project once QGIS has finished its display indexes."""
    from qgis.core import QgsProject
    settle()
    QgsProject.instance().clear()
