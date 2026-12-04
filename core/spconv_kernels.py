"""One fixed spconv kernel for the float32 forward convolutions.

spconv chooses the kernel of each convolution shape at its first use in a
process: it times every compiled kernel that fits and keeps the fastest.
Timings vary between QGIS sessions, so two sessions could pick different
kernels for the same shape. The kernels sum in different orders, and in
1.4.0 tests that changed up to 4 labels in 80,031 points between sessions
(Airborne and Mobile mapping models, 20 fresh sessions each).

Here the tuner keeps one float32 forward tile, m32n64k16 (the one spconv's
own timing picked for the 144-channel layers in every session measured).
With it, 20 of 20 sessions gave identical labels for each model. Half
precision, integer and backward kernels keep spconv's full list.

The tuner is a module global of spconv 2.3 (``spconv.algo.CONV_CPP``, also
read as ``spconv.pytorch.ops.CONV_CPP``), not a documented setting. When an
spconv build lacks these names or the tile, nothing is changed and spconv
keeps its own choice; the run log says so.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

_LOG = logging.getLogger(__name__)

TILE = "m32n64k16"
_FP32_SIMT = "Simt_f32f32f32f32f32"
_lock = threading.Lock()
# None: not tried in this process; True: pinned; False: left to spconv.
_state = {"pinned": None}


def _forward(desp) -> bool:
    op_type = getattr(desp, "op_type", None)
    return getattr(op_type, "value", None) == 0


def _pinned_tuner(algo):
    """A ConvTunerSimple whose float32 forward kernels are the TILE ones
    with alignment 1 (they fit any channel count); None when this spconv
    build has no such kernel."""
    descriptions = [algo.algocore.get_conv_algo_desp_from_param(param)
                    for param in algo.ALL_IMPGEMM_PARAMS]
    kept, pinned = [], []
    for desp in descriptions:
        name = str(desp)
        if name.startswith(_FP32_SIMT) and _forward(desp):
            if f"_{TILE}m" not in name:
                continue
            pinned.append(name)
        kept.append(desp)
    if not any("A1_" in name for name in pinned):
        return None, pinned
    return algo.ConvTunerSimple(kept), pinned


def pin_fp32_kernel(log: Optional[Callable[[str], None]] = None) -> bool:
    """Make spconv use the TILE kernel for every float32 forward convolution
    of this process. Called before a model's first convolution; later calls
    return the first answer. True when the kernel is pinned."""
    log = log if log is not None else (lambda message: None)
    with _lock:
        if _state["pinned"] is not None:
            return _state["pinned"]
        try:
            import spconv.algo as algo
            import spconv.pytorch.ops as ops
            if not (hasattr(algo, "CONV_CPP") and hasattr(ops, "CONV_CPP")):
                raise AttributeError("CONV_CPP")
            tuner, names = _pinned_tuner(algo)
        except Exception as exc:  # an spconv build without these internals
            _LOG.debug("spconv kernel pin not possible", exc_info=True)
            log("spconv: this spconv build chooses its own kernels "
                f"({type(exc).__name__}); labels can differ by a few points "
                "between QGIS sessions.")
            _state["pinned"] = False
            return False
        if tuner is None:
            log(f"spconv: this spconv build has no {TILE} kernel; it chooses "
                "its own kernels, and labels can differ by a few points between "
                "QGIS sessions.")
            _state["pinned"] = False
            return False
        algo.CONV_CPP = tuner
        ops.CONV_CPP = tuner
        _LOG.info("spconv float32 forward kernels pinned: %s", ", ".join(names))
        log(f"spconv: one fixed kernel ({TILE}) for the convolutions, so every "
            "session gives the same labels.")
        _state["pinned"] = True
        return True
