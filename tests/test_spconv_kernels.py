"""spconv's float32 forward convolutions use one fixed kernel tile, so the
labels do not depend on spconv's timing in a QGIS session; an spconv build
without the internals or the tile is left as it is, and the log says so."""

import sys
import types
import unittest
from unittest import mock

from _load import load_plugin_module

kernels = load_plugin_module("core.spconv_kernels")


class _Desp:
    def __init__(self, name, forward=True):
        self.name = name
        self.op_type = types.SimpleNamespace(value=0 if forward else 1)

    def __str__(self):
        return self.name


SIMT = "Simt_f32f32f32f32f32tnt_"
DESPS = [_Desp(SIMT + "m32n64k16m32n32k8A1_200_C301LLL_SK"),
         _Desp(SIMT + "m32n64k16m32n32k8A1_200_C301LLL_SKD"),
         _Desp(SIMT + "m64n128k8m32n64k8A1_200_C301LLL_SK"),
         _Desp(SIMT + "m128n64k8m64n32k8A1_200_C301LLL_SK"),
         _Desp(SIMT + "m64n64k8m32n32k8A1_200_C301LLL_SK", forward=False),
         _Desp("Turing_f16f16f16f32f32tnt_m64n128k32m32n64k32A8T1688_200_C301LLL_SK")]


def fake_spconv(desps=DESPS, with_conv_cpp=True):
    algo = types.ModuleType("spconv.algo")
    algo.ALL_IMPGEMM_PARAMS = list(range(len(desps)))
    algo.algocore = types.SimpleNamespace(get_conv_algo_desp_from_param=lambda i: desps[i])
    algo.ConvTunerSimple = lambda kept: ("tuner", [str(d) for d in kept])
    ops = types.ModuleType("spconv.pytorch.ops")
    if with_conv_cpp:
        algo.CONV_CPP = ops.CONV_CPP = "default tuner"
    spconv = types.ModuleType("spconv")
    pytorch = types.ModuleType("spconv.pytorch")
    spconv.algo, spconv.pytorch, pytorch.ops = algo, pytorch, ops
    return {"spconv": spconv, "spconv.algo": algo, "spconv.pytorch": pytorch,
            "spconv.pytorch.ops": ops}


class SpconvKernelPin(unittest.TestCase):
    def setUp(self):
        kernels._state["pinned"] = None
        self.addCleanup(kernels._state.update, pinned=None)
        self.messages = []

    def pin(self, modules):
        with mock.patch.dict(sys.modules, modules):
            return kernels.pin_fp32_kernel(self.messages.append)

    def test_only_the_tile_is_kept_for_float32_forward(self):
        modules = fake_spconv()
        self.assertTrue(self.pin(modules))
        tuner = modules["spconv.algo"].CONV_CPP
        self.assertIs(tuner, modules["spconv.pytorch.ops"].CONV_CPP)
        kept = tuner[1]
        self.assertEqual([k for k in kept if k.startswith(SIMT) and "m32n64k16" in k],
                         [str(DESPS[0]), str(DESPS[1])])
        self.assertNotIn(str(DESPS[2]), kept)
        self.assertNotIn(str(DESPS[3]), kept)
        # Backward and half precision kernels keep the full list.
        self.assertIn(str(DESPS[4]), kept)
        self.assertIn(str(DESPS[5]), kept)
        self.assertEqual(len(self.messages), 1)
        self.assertIn("m32n64k16", self.messages[0])

    def test_the_answer_is_given_once_per_process(self):
        modules = fake_spconv()
        self.assertTrue(self.pin(modules))
        modules["spconv.algo"].CONV_CPP = "changed"
        self.assertTrue(self.pin(fake_spconv(with_conv_cpp=False)))
        self.assertEqual(modules["spconv.algo"].CONV_CPP, "changed")
        self.assertEqual(len(self.messages), 1)

    def test_a_build_without_the_tile_is_left_alone(self):
        modules = fake_spconv([d for d in DESPS if "m32n64k16" not in str(d)])
        self.assertFalse(self.pin(modules))
        self.assertEqual(modules["spconv.algo"].CONV_CPP, "default tuner")
        self.assertIn("no m32n64k16 kernel", self.messages[0])

    def test_a_build_without_the_tuner_global_is_left_alone(self):
        modules = fake_spconv(with_conv_cpp=False)
        self.assertFalse(self.pin(modules))
        self.assertFalse(hasattr(modules["spconv.algo"], "CONV_CPP"))
        self.assertIn("chooses its own kernels", self.messages[0])

    def test_a_build_with_other_internals_is_left_alone(self):
        modules = fake_spconv()
        del modules["spconv.algo"].algocore
        self.assertFalse(self.pin(modules))
        self.assertEqual(modules["spconv.algo"].CONV_CPP, "default tuner")
        self.assertIn("AttributeError", self.messages[0])


if __name__ == "__main__":
    unittest.main()
