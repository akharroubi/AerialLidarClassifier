"""One classification at a time in a QGIS session.

The dock and Processing (the toolbox, the Graphical Modeler, scripts) can
start runs at the same time. Two runs would share the GPU's memory and its
allocator setting (process-wide in PyTorch), and each run plans its RAM use
as if it were alone. So a run waits for the previous one to finish.

The lock outlives a reload or an update of the plugin (``session_object``):
QGIS then imports the plugin's modules again, and a run cancelled by the
unload may still be finishing a step it cannot interrupt (loading the
model, writing a file). A run started meanwhile waits for it and says so.

No QGIS or torch imports (unit-testable anywhere).
"""

from __future__ import annotations

import sys
import threading
import types
from contextlib import contextmanager
from typing import Callable, Optional

# A module of its own in sys.modules, made here and never imported from a
# file. On a reload, an update or when the plugin is turned off and on,
# QGIS removes every module of the plugin from sys.modules
# (qgis.utils._unloadPluginModules) and imports them again: a lock kept in
# a module global would then be a new lock, unknown to the code still
# running. This module is not one of the plugin's, so it stays.
_SESSION_MODULE = "_aerial_lidar_classifier_session"


def session_object(name: str, make: Callable[[], object]):
    """The object named ``name`` that every copy of the plugin's modules in
    this QGIS session shares, made by ``make()`` the first time it is asked
    for and kept for the rest of the session. ``name`` carries a version
    (``"run_lock_v1"``): a later layout gets another name."""
    holder = sys.modules.get(_SESSION_MODULE)
    if holder is None:
        holder = sys.modules.setdefault(_SESSION_MODULE, types.ModuleType(
            _SESSION_MODULE, "State of the LiDAR AI Classifier plugin kept across its reloads."))
    try:
        return holder.__dict__[name]
    except KeyError:
        # Two threads may both make one: the first one stored is the one used.
        return holder.__dict__.setdefault(name, make())


def _new_state():
    # holder: the cancel callback of the run that holds the lock (None when
    # it has none or the lock is free).
    return types.SimpleNamespace(lock=threading.Lock(), holder=None)


_STATE = session_object("run_lock_v1", _new_state)
_RUN_LOCK = _STATE.lock

_WAIT_TEXT = ("Another classification is running in this QGIS session; this one "
              "starts when it finishes.")
_WAIT_CANCELLED_TEXT = (
    "Another classification is running in this QGIS session: it was cancelled and "
    "finishes the step under way first, such as loading the model or writing a file. "
    "This one starts when it has stopped.")


def _holder_cancelled() -> bool:
    holder = _STATE.holder
    if holder is None:
        return False
    try:
        return bool(holder())
    except Exception:
        # The run that holds the lock is gone meanwhile (its task deleted).
        return False


@contextmanager
def exclusive_run(cancel_callback: Optional[Callable[[], bool]] = None,
                  log: Optional[Callable[[str], None]] = None, poll_s: float = 0.5):
    """Hold the plugin's run lock for the duration of the block.

    Waits while another run holds it, checking ``cancel_callback`` every
    ``poll_s`` seconds (InterruptedError when it returns True); says once
    through ``log`` that the run is waiting, and whether the run it waits
    for was cancelled and is stopping."""
    if not _RUN_LOCK.acquire(blocking=False):
        if log is not None:
            log(_WAIT_CANCELLED_TEXT if _holder_cancelled() else _WAIT_TEXT)
        while not _RUN_LOCK.acquire(timeout=poll_s):
            if cancel_callback is not None and cancel_callback():
                raise InterruptedError()
    _STATE.holder = cancel_callback
    try:
        yield
    finally:
        _STATE.holder = None
        _RUN_LOCK.release()
