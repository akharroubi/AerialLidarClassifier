"""The GPU memory allocator mode of a run is the one chosen when the run was
created: ``preferred_mode`` gives it (environment override, then the
setting), the run keeps it, and the LitePT-L backend hands it to
``configure_cuda_allocator`` when the model is loaded, which can be much
later (the run waited for another one, or for its weights).

Run with the plugin environment's Python (torch is needed; no GPU, no
weights: the model itself is replaced by a stand-in and the load stops at
the allocator step).
"""

import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import PACKAGE, PLUGIN_ROOT, load_plugin_module  # noqa: E402

alloc = load_plugin_module("core.cuda_allocator")


@pytest.fixture
def clean_environment():
    with mock.patch.dict(os.environ):
        for name in (alloc.ENV_OVERRIDE, "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
            os.environ.pop(name, None)
        yield


def test_the_mode_of_a_run_is_the_override_then_the_value_given(clean_environment):
    # The dock gives the value of its control: used as the setting.
    for value in alloc.MODES:
        assert alloc.preferred_mode(value) == value
    assert alloc.preferred_mode(" Standard ") == "standard"
    assert alloc.preferred_mode("bogus") == "auto"
    assert alloc.preferred_mode("") == "auto"
    # The environment override wins, as it does when the setting is read.
    os.environ[alloc.ENV_OVERRIDE] = "expandable"
    assert alloc.preferred_mode("standard") == "expandable"
    assert alloc.preferred_mode() == "expandable"
    os.environ[alloc.ENV_OVERRIDE] = "bogus"
    assert alloc.preferred_mode("standard") == "auto"


class _Stop(Exception):
    """Raised by the stand-in allocator step: the load ends there."""


def _mode_handed_to_the_allocator(set_mode):
    """Load a LitePT-L backend up to its allocator step (the model, its
    weights and spconv are stand-ins) and return the ``mode`` it hands to
    ``configure_cuda_allocator``. ``set_mode(backend)`` is called first."""
    torch = pytest.importorskip("torch")
    litept = load_plugin_module("core.backends.litept")
    weights = load_plugin_module("utils.weights")
    backend = litept.LitePTBackend(PLUGIN_ROOT / "core/litept_l_dales_10cm.json", "unused.pth")
    set_mode(backend)
    handed = []

    def configure(torch_module, log=None, mode=None, **kwargs):
        handed.append(mode)
        raise _Stop()

    @contextmanager
    def no_weights(path, model_id):
        yield object()

    model_module = types.ModuleType(f"{PACKAGE}.core.litept.model")
    model_module.LitePT = mock.Mock()
    package = types.ModuleType(f"{PACKAGE}.core.litept")
    package.__path__ = []
    spconv = types.ModuleType("spconv")
    spconv.pytorch = types.ModuleType("spconv.pytorch")
    state = {"backbone.weight": torch.zeros(1), "seg_head.weight": torch.zeros(1)}
    with mock.patch.dict(sys.modules, {model_module.__name__: model_module,
                                       package.__name__: package,
                                       "spconv": spconv, "spconv.pytorch": spconv.pytorch}), \
            mock.patch.object(torch.cuda, "is_available", return_value=True), \
            mock.patch.object(torch, "load", return_value=state), \
            mock.patch.object(torch.nn, "Linear", return_value=mock.Mock()), \
            mock.patch.object(weights, "verified_weights", no_weights), \
            mock.patch.object(alloc, "configure_cuda_allocator", configure):
        with pytest.raises(_Stop):
            backend.load("cuda")
    assert len(handed) == 1
    return handed[0]


def test_the_backend_hands_the_mode_of_its_run_to_the_allocator():
    def chosen(mode):
        return lambda backend: setattr(backend, "allocator_mode", mode)
    for mode in alloc.MODES:
        assert _mode_handed_to_the_allocator(chosen(mode)) == mode
    # A backend nobody gave a mode to: None, which reads the user's
    # preference at that moment, as every version before did.
    assert _mode_handed_to_the_allocator(lambda backend: None) is None


def test_the_allocator_applies_the_mode_it_is_given_not_the_setting(clean_environment):
    """The setting says "expandable" by the time the model is loaded; the
    run was created with "standard": the standard allocator is applied."""
    calls, messages = [], []
    torch = types.SimpleNamespace(_C=types.SimpleNamespace(
        _accelerator_setAllocatorSettings=calls.append))
    with mock.patch.object(alloc, "preferred_mode", return_value="expandable") as read:
        applied = alloc.configure_cuda_allocator(torch, messages.append, mode="standard")
        assert applied == "standard"
        assert calls == ["expandable_segments:False"]
        read.assert_not_called()
        # No mode given: the preference is read then, as before.
        calls.clear()
        probe = mock.patch.object(alloc, "_probe")
        with probe:
            assert alloc.configure_cuda_allocator(torch, messages.append) == "expandable"
        assert calls == ["expandable_segments:True"]
        read.assert_called_once_with()
    assert messages[0] == "CUDA memory: PyTorch's standard allocator (plugin setting)."
