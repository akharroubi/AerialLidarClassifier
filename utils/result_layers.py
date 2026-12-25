"""Loads the layers that a finished run of a tool hands over to the project.

QGIS does this itself after a run from its toolbox. A panel that starts an
algorithm has to ask for it, and the function that does it is not part of the
stable interface of QGIS: up to 4.2 it is in the Processing plugin, from 4.4
on in the Processing registry, with its arguments in another order.
"""
import logging

from qgis.core import QgsApplication, QgsProcessingUtils

_LOG = logging.getLogger(__name__)


def load_results(algorithm, context, parameters, feedback) -> bool:
    """Load the layers of a finished run, as QGIS does. True when all of them
    could be loaded; the reasons of the others are in ``feedback``."""
    try:
        from processing.gui.Postprocessing import handleAlgorithmResults
    except ImportError:
        try:
            registry = QgsApplication.processingRegistry()
            return bool(registry.handleAlgorithmResults(algorithm, context, parameters, feedback))
        except (AttributeError, TypeError):
            # Neither function, or one that is called in another way: nothing was loaded yet.
            _LOG.info("This QGIS version loads results in another way", exc_info=True)
            return _load(context, feedback)
    return handleAlgorithmResults(algorithm, context, feedback, parameters=parameters) is not False


def _load(context, feedback) -> bool:
    """The same with the stable interface of QGIS only: names, groups, the
    order in a group and the style of the tool."""
    found, lost = [], []
    for source, details in context.layersToLoadOnCompletion().items():
        layer = QgsProcessingUtils.mapLayerFromString(
            source, context, typeHint=details.layerTypeHint)
        if layer is None:
            lost.append(str(source))
            continue
        details.setOutputLayerName(layer)
        found.append((details.layerSortKey or 0, layer, details))
    # A higher order is higher in the group: it is put on top of the lower ones.
    for _order, layer, details in sorted(found, key=lambda entry: entry[0]):
        project = details.project or context.project()
        owned = context.temporaryLayerStore().takeMapLayer(layer)
        if project is None or owned is None:
            continue
        group = root = project.layerTreeRoot()
        if details.groupName:
            group = root.findGroup(details.groupName) or root.insertGroup(0, details.groupName)
        project.addMapLayer(owned, False)
        group.insertLayer(0, owned)
    for _order, layer, details in found:
        if details.postProcessor() is not None:
            details.postProcessor().postProcessLayer(layer, context, feedback)
    if lost:
        feedback.reportError("These results could not be loaded:\n" + "\n".join(lost))
    return not lost
