"""CPU-only tests of the ComfyUI-managed latent upscaler lifecycle.

No ComfyUI install or 691 MB checkpoint is required; mock the memory
manager, model, and patcher while running the actual upscaler functions.
"""
import ast
from pathlib import Path
import types
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ast.parse((ROOT / "latent_upscaler.py").read_text(encoding="utf-8"))


def extract(*names, ns):
    nodes = [node for node in SOURCE.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names), names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "latent_upscaler.py", "exec"), ns)


class DummyModel:
    def __init__(self):
        self.calls = 0
        self.oom = False

    def __call__(self, x, scale, target_size, enable_chunking):
        self.calls += 1
        assert enable_chunking
        if self.oom:
            raise RuntimeError("CUDA out of memory")
        return F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)


class DummyPatcher:
    def __init__(self, model=None):
        self.model = model or DummyModel()
        self.unpatch_calls = []

    def unpatch_model(self, device_to):
        self.unpatch_calls.append(device_to)


class DummyManagement:
    def __init__(self):
        self.loads = []
        self.unloads = []
        self.clears = 0
        self.load_oom = False

    def get_torch_device(self):
        return torch.device("cpu")

    def load_models_gpu(self, patchers, memory_required, force_full_load):
        self.loads.append((patchers, memory_required, force_full_load))
        if self.load_oom:
            raise RuntimeError("CUDA out of memory while loading")

    def unload_model_and_clones(self, patcher):
        self.unloads.append(patcher)

    def soft_empty_cache(self):
        self.clears += 1


class RefineMemoryTests(unittest.TestCase):
    def setUp(self):
        self.manager = DummyManagement()
        self.patcher = DummyPatcher()
        self.ns = {
            "torch": torch,
            "mm": self.manager,
            "VAE_DOWNSAMPLE": 16,
            "LATENTS_MEAN": [0.0] * 24,
            "LATENTS_STD": [1.0] * 24,
            "ensure_upscale_model": lambda progress=None: "fake.safetensors",
            "_load_model": lambda path, device: self.patcher,
        }
        extract("target_dimensions", "_upscale_memory_required", "upscale_video_latent", ns=self.ns)
        self.video = torch.randn((1, 24, 3, 2, 2), dtype=torch.float32)

    def test_normal_upscale_managed_and_unloaded(self):
        result, width, height = self.ns["upscale_video_latent"](self.video, 2.0)
        self.assertEqual((width, height), (64, 64))
        self.assertEqual(tuple(result.shape), (1, 24, 3, 4, 4))
        self.assertEqual(result.dtype, self.video.dtype)
        self.assertEqual(result.device, self.video.device)
        self.assertEqual(self.patcher.model.calls, 1)
        self.assertEqual(self.manager.loads[0][0], [self.patcher])
        self.assertTrue(self.manager.loads[0][2])  # full-weight load required
        self.assertGreater(self.manager.loads[0][1], 0)
        self.assertEqual(self.manager.unloads, [self.patcher])
        self.assertEqual(self.manager.clears, 1)
        self.assertEqual(self.patcher.unpatch_calls, [])

    def test_compute_oom_unloads_and_is_repeatable(self):
        self.patcher.model.oom = True
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self.ns["upscale_video_latent"](self.video, 2.0)
        self.assertEqual(self.manager.unloads, [self.patcher, self.patcher])
        self.assertEqual(self.manager.clears, 2)
        self.patcher.model.oom = False
        self.ns["upscale_video_latent"](self.video, 2.0)
        self.assertEqual(self.manager.unloads, [self.patcher] * 3)

    def test_load_oom_recovers_partial_load(self):
        self.manager.load_oom = True
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory while loading"):
            self.ns["upscale_video_latent"](self.video, 2.0)
        self.assertEqual(self.manager.unloads, [self.patcher])
        self.assertEqual(self.patcher.unpatch_calls, [torch.device("cpu")])
        self.assertEqual(self.manager.clears, 1)

    def test_no_resize_does_not_load_any_models(self):
        result, width, height = self.ns["upscale_video_latent"](self.video, 1.0)
        self.assertIs(result, self.video)
        self.assertEqual((width, height), (32, 32))
        self.assertEqual(self.manager.loads, [])
        self.assertEqual(self.manager.unloads, [])

    def test_temporal_memory_estimate_is_bounded_by_chunk(self):
        memory = self.ns["_upscale_memory_required"]
        a = memory(torch.zeros((1, 24, 100, 2, 2)), 4, 4)
        b = memory(torch.zeros((1, 24, 200, 2, 2)), 4, 4)
        self.assertGreater(a, 0)
        self.assertLess(b, a * 2.5)  # temporal features are chunked

    def test_patcher_is_cpu_offloaded_and_cached(self):
        class MockBase:
            def to(self, dtype):
                self.dtype = dtype
                return self

            def load_state_dict(self, state, strict):
                self.state = state
                self.strict = strict

            def eval(self):
                return self

            def requires_grad_(self, value):
                return self

        class ModelPatcher:
            def __init__(self, model, load_device, offload_device):
                self.model = model
                self.load_device = load_device
                self.offload_device = offload_device

        ns = {
            "_CACHE": {},
            "_load_state": lambda path: {"key": torch.tensor([1])},
            "_detect": lambda sd: {"in_channels": 24},
            "LatentResizer3D": lambda **kwargs: MockBase(),
            "torch": torch,
            "comfy": types.SimpleNamespace(model_patcher=types.SimpleNamespace(ModelPatcher=ModelPatcher)),
        }
        extract("_load_model", ns=ns)
        patcher = ns["_load_model"]("fake.safetensors", torch.device("cpu"))
        self.assertIs(ns["_load_model"]("fake.safetensors", torch.device("cpu")), patcher)
        self.assertEqual(len(ns["_CACHE"]), 1)
        self.assertEqual(patcher.offload_device, torch.device("cpu"))
        self.assertEqual(patcher.model.dtype, torch.bfloat16)
        self.assertTrue(patcher.model.strict)


if __name__ == "__main__":
    unittest.main()
