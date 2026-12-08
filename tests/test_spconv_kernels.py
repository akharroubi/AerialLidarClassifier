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


class _CompileInfo:
    """What the CUDA 12 builds of spconv answer."""
    compiled = [(6, 0), (7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0)]

    @classmethod
    def arch_is_compiled_gemm(cls, arch):
        return tuple(arch) in cls.compiled

    @classmethod
    def gemm_algo_can_use_ptx(cls, min_arch, arch):
        return tuple(arch) >= cls.compiled[-1]

    @classmethod
    def get_compiled_gemm_cuda_arch(cls):
        return list(cls.compiled)


def fake_spconv_with_capability(capability, compile_info=_CompileInfo):
    """spconv as far as the capability route uses it; ``capability`` is a
    one-item list, so a test can change the GPU spconv sees."""
    modules = fake_spconv()
    modules["spconv.pytorch.ops"].get_arch = lambda: capability[0]
    if compile_info is not None:
        core_cc = types.ModuleType("spconv.core_cc")
        cumm = types.ModuleType("spconv.core_cc.cumm")
        common = types.ModuleType("spconv.core_cc.cumm.common")
        common.CompileInfo = compile_info
        core_cc.cumm, cumm.common = cumm, common
        modules["spconv"].core_cc = core_cc
        modules.update({"spconv.core_cc": core_cc, "spconv.core_cc.cumm": cumm,
                        "spconv.core_cc.cumm.common": common})
    return modules


def fake_torch(capability):
    return types.SimpleNamespace(cuda=types.SimpleNamespace(
        get_device_capability=lambda device=None: capability[0]))


class CompiledKernelsOfTheGpuGeneration(unittest.TestCase):
    def setUp(self):
        kernels._said.clear()
        self.addCleanup(kernels._said.clear)
        self.messages = []

    def test_route_by_compute_capability(self):
        route = lambda arch: kernels.route_for(arch, _CompileInfo)
        for arch in _CompileInfo.compiled:
            self.assertEqual(route(arch), (kernels.NATIVE, arch))
        # GTX 10 series and Quadro P series (6.1), and other capabilities
        # between two compiled ones: the nearest earlier one, same major.
        self.assertEqual(route((6, 1)), (kernels.SAME_GENERATION, (6, 0)))
        self.assertEqual(route((6, 2)), (kernels.SAME_GENERATION, (6, 0)))
        self.assertEqual(route((7, 2)), (kernels.SAME_GENERATION, (7, 0)))
        self.assertEqual(route((8, 7)), (kernels.SAME_GENERATION, (8, 6)))
        # Newer than the wheel: left to the driver, capability unchanged.
        self.assertEqual(route((10, 0)), (kernels.PTX, (10, 0)))
        self.assertEqual(route((12, 0)), (kernels.PTX, (12, 0)))
        # Older than every compiled capability: never given a later one.
        self.assertEqual(route((5, 2)), (kernels.UNCOMPILED, (5, 2)))
        self.assertEqual(route((3, 7)), (kernels.UNCOMPILED, (3, 7)))

    def test_a_gtx10_card_is_given_the_kernels_of_its_generation(self):
        capability = [(6, 1)]
        modules = fake_spconv_with_capability(capability)
        ops = modules["spconv.pytorch.ops"]
        with mock.patch.dict(sys.modules, modules):
            answer = kernels.use_compiled_kernels(fake_torch(capability), self.messages.append)
            routed = ops.get_arch
            again = kernels.use_compiled_kernels(fake_torch(capability), self.messages.append)
        self.assertEqual(answer, (kernels.SAME_GENERATION, (6, 1), (6, 0)))
        self.assertEqual(again, answer)
        self.assertEqual(ops.get_arch(), (6, 0))
        # Installed once, said once.
        self.assertIs(ops.get_arch, routed)
        self.assertEqual(len(self.messages), 1)
        self.assertIn("compute capability 6.1", self.messages[0])
        self.assertIn("kernels compiled for 6.0", self.messages[0])

    def test_a_gpu_with_its_own_kernels_keeps_its_capability(self):
        for arch, route in (((8, 6), kernels.NATIVE), ((12, 0), kernels.PTX),
                            ((5, 2), kernels.UNCOMPILED)):
            capability = [arch]
            modules = fake_spconv_with_capability(capability)
            with mock.patch.dict(sys.modules, modules):
                answer = kernels.use_compiled_kernels(fake_torch(capability), self.messages.append)
            self.assertEqual(answer, (route, arch, arch))
            self.assertEqual(modules["spconv.pytorch.ops"].get_arch(), arch)
        self.assertEqual(self.messages, [])

    def test_each_gpu_of_a_computer_keeps_its_own_answer(self):
        capability = [(8, 6)]
        modules = fake_spconv_with_capability(capability)
        ops = modules["spconv.pytorch.ops"]
        with mock.patch.dict(sys.modules, modules):
            kernels.use_compiled_kernels(fake_torch(capability), self.messages.append)
        self.assertEqual(ops.get_arch(), (8, 6))
        capability[0] = (6, 1)
        self.assertEqual(ops.get_arch(), (6, 0))
        capability[0] = (8, 6)
        self.assertEqual(ops.get_arch(), (8, 6))

    def test_a_build_with_other_internals_keeps_its_own_behaviour(self):
        capability = [(6, 1)]
        modules = fake_spconv_with_capability(capability, compile_info=None)
        original = modules["spconv.pytorch.ops"].get_arch
        # None in sys.modules makes the import fail, also when another test
        # of the session has imported the real spconv.
        blocked = dict(modules, **{"spconv.core_cc": None, "spconv.core_cc.cumm": None,
                                   "spconv.core_cc.cumm.common": None})
        with mock.patch.dict(sys.modules, blocked):
            answer = kernels.use_compiled_kernels(fake_torch(capability), self.messages.append)
        self.assertEqual(answer, (kernels.UNKNOWN, None, None))
        self.assertIs(modules["spconv.pytorch.ops"].get_arch, original)
        self.assertEqual(self.messages, [])

    def test_a_route_that_fails_answers_like_spconv(self):
        class Broken(_CompileInfo):
            @classmethod
            def arch_is_compiled_gemm(cls, arch):
                raise RuntimeError("changed")

        routed = kernels._routed(lambda: (6, 1), Broken)
        self.assertEqual(routed(), (6, 1))


if __name__ == "__main__":
    unittest.main()
