"""One fixed spconv kernel for the float32 forward convolutions, and the
kernels of the right GPU generation.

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

The second half of this module (``use_compiled_kernels``) gives spconv the
kernels of the same GPU generation when the exact compute capability of the
GPU has none compiled.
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


# ---------------------------------------------------------------------------
# GPU generations without compiled convolution kernels
# ---------------------------------------------------------------------------
#
# spconv's wheels compile the convolution kernels for a list of compute
# capabilities (6.0, 7.0, 7.5, 8.0, 8.6, 8.9 and 9.0 in the CUDA 12 builds)
# and look the GPU up by exact match. A GPU between two entries, such as
# 6.1 (GeForce GTX 10 series, Quadro P series), is then sent to run-time
# compilation, which needs the NVIDIA CUDA Toolkit on the computer and
# fails without it ("nvrtc compile failed"). The kernels compiled for 6.0
# run on 6.1: code of one capability runs on every later one of the same
# major number. spconv is therefore given the nearest compiled capability
# of the same generation.

NATIVE = "native"            # kernels compiled for this capability
PTX = "ptx"                  # newer than the wheel: the driver compiles
SAME_GENERATION = "same generation"   # kernels of an earlier capability, same major
UNCOMPILED = "uncompiled"    # nothing compiled that this GPU can run
UNKNOWN = "unknown"          # spconv's internals were not as expected

_ROUTE_ATTRIBUTE = "_alc_original_get_arch"
_said = set()


def route_for(arch, compile_info):
    """``(route, capability given to spconv)`` for a GPU of compute
    capability ``arch``, from what the installed spconv build has compiled."""
    arch = (int(arch[0]), int(arch[1]))
    if compile_info.arch_is_compiled_gemm(arch):
        return NATIVE, arch
    if compile_info.gemm_algo_can_use_ptx((0, 0), arch):
        return PTX, arch
    earlier = [(int(a[0]), int(a[1])) for a in compile_info.get_compiled_gemm_cuda_arch()]
    earlier = [a for a in earlier if a[0] == arch[0] and a <= arch]
    if earlier:
        return SAME_GENERATION, max(earlier)
    return UNCOMPILED, arch


def _routed(original, compile_info):
    """spconv's ``get_arch`` answering with the capability whose kernels the
    GPU runs. Decided per capability, so several GPUs keep their own."""
    answers = {}

    def get_arch():
        arch = original()
        try:
            key = (int(arch[0]), int(arch[1]))
            if key not in answers:
                answers[key] = route_for(key, compile_info)[1]
            return answers[key]
        except Exception:  # never worse than spconv's own answer
            _LOG.debug("spconv capability route failed", exc_info=True)
            return arch

    setattr(get_arch, _ROUTE_ATTRIBUTE, original)
    return get_arch


def use_compiled_kernels(torch, log: Optional[Callable[[str], None]] = None):
    """Make spconv use, on a GPU whose exact compute capability has no
    compiled convolution kernels, the ones of the same generation.

    Returns ``(route, capability of the GPU, capability given to spconv)``;
    ``(UNKNOWN, None, None)`` when this spconv build has other internals
    (spconv then keeps its own behaviour). Safe to call for every model."""
    log = log if log is not None else (lambda message: None)
    with _lock:
        try:
            import spconv.pytorch.ops as ops
            from spconv.core_cc.cumm.common import CompileInfo
            current = ops.get_arch
            if getattr(current, _ROUTE_ATTRIBUTE, None) is None:
                ops.get_arch = _routed(current, CompileInfo)
            arch = torch.cuda.get_device_capability()
            arch = (int(arch[0]), int(arch[1]))
            route, used = route_for(arch, CompileInfo)
        except Exception:
            _LOG.debug("spconv capability route not possible", exc_info=True)
            return UNKNOWN, None, None
        if route == SAME_GENERATION and arch not in _said:
            _said.add(arch)
            log(f"spconv: this GPU (compute capability {arch[0]}.{arch[1]}) uses the "
                f"kernels compiled for {used[0]}.{used[1]}, the same GPU generation.")
        return route, arch, used
