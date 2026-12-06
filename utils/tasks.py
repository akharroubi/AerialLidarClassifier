"""What follows a QGIS task is started after the task manager is done with it.

A task given to the QGIS task manager from inside ``finished`` of another
task is sometimes never started: it stays queued for good, and what waits
for it (a window that says "asking...") waits for ever. Measured with QGIS
alone, without the plugin, on Windows with QGIS 3.44.10 and QGIS 4.2.2:
five tasks were left queued within 155 to 617 pairs of tasks when the
second was added inside ``finished`` of the first, and none in 4,000 pairs
when it was added after ``finished`` had returned, or from a slot of the
first task's own ``taskCompleted`` signal.

So no task of the plugin calls what comes next from inside its
``finished``: it hands it to the event loop with ``after_finished``. The
licence window, which activates a key right after it freed the key's
places, is the case that showed it.
"""

from qgis.PyQt.QtCore import QTimer


def after_finished(callback) -> None:
    """Call ``callback()`` from the event loop of the QGIS window, once the
    ``finished`` that is running has returned and the task manager is done
    with its task. To be called in the thread of the QGIS window, where
    ``finished`` runs.

    ``callback`` must be a plain function or a lambda, not a method of the
    task: the task manager deletes the task right after ``finished``, and Qt
    drops a call whose receiver was deleted. A lambda that holds the task
    keeps its Python side alive until it has run."""
    QTimer.singleShot(0, callback)
