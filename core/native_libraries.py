"""The first loading of the libraries the models run on.

spconv, the library of the NVIDIA GPU models, remembers the Python state of
the thread that loads it first, and goes back to that state whenever it calls
into Python from the same thread (its pybind11 is older than their pull
request 5870, which ended this). QGIS runs tasks in threads that it uses
again, and gives every run a Python state of its own that is gone when the
run ends. So when a run loaded spconv, the next run in the same thread waited
for a lock that this thread held itself, and QGIS stopped answering: a
Processing batch on an NVIDIA card stopped at its second file.

A library is therefore loaded in a thread that ends with the loading. No run
ever has that thread again, and spconv then asks Python for the state of the
thread it is called in. In the main thread, whose state stays as long as QGIS
does, a library is loaded directly.

No QGIS or torch imports (unit-testable anywhere).
"""

from __future__ import annotations

import importlib
import sys
import threading


def _is_loaded(name: str) -> bool:
    """Whether the module is there and no thread is still loading it."""
    module = sys.modules.get(name)
    return module is not None and not getattr(
        getattr(module, "__spec__", None), "_initializing", False)


def load_library(name: str):
    """Import the module ``name`` (``"spconv.pytorch"``) and return it.

    Raises what its import raises. Call it before the first ``import`` of a
    library in code that QGIS runs in a task (Processing, the panel's run)."""
    if threading.get_ident() == threading.main_thread().ident:
        return importlib.import_module(name)
    if not _is_loaded(name):
        failed = []

        def load():
            try:
                importlib.import_module(name)
            except BaseException as exc:  # noqa: B902 - raised again by the caller's thread
                failed.append(exc)

        loader = threading.Thread(target=load, name=f"alc-load-{name}", daemon=True)
        loader.start()
        loader.join()
        if failed:
            raise failed[0]
    return sys.modules[name]
