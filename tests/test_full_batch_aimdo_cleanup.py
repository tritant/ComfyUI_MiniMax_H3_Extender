"""CPU-only checks for the native AIMDO cleanup at Full Batch boundaries.

Uses the same per-node API sequence as ComfyUI/execution.py. These are tests
of invocation/placement, not of GPU memory usage or AIMDO's CUDA internals.
"""
import ast
from contextlib import contextmanager
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXTENDER = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
INDEPENDENT = ast.parse((ROOT / "ref2va_independent.py").read_text(encoding="utf-8"))


def _function(name):
    return next(node for node in EXTENDER.body if isinstance(node, ast.FunctionDef) and node.name == name)


@contextmanager
def _comfy_modules(events, *, aimdo=True, fail_on=None):
    def action(label):
        def inner():
            events.append(label)
            if label == fail_on:
                raise RuntimeError(f"test simulated {label} failure")
        return inner

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    comfy.memory_management = types.ModuleType("comfy.memory_management")
    comfy.memory_management.aimdo_enabled = aimdo
    comfy.model_prefetch = types.ModuleType("comfy.model_prefetch")
    comfy.model_prefetch.cleanup_prefetch_queues = action("prefetch")
    comfy.model_management = types.ModuleType("comfy.model_management")
    comfy.model_management.reset_cast_buffers = action("cast")
    aimdo_mod = types.ModuleType("comfy_aimdo")
    aimdo_mod.__path__ = []
    aimdo_mod.model_vbar = types.ModuleType("comfy_aimdo.model_vbar")
    aimdo_mod.model_vbar.vbars_reset_watermark_limits = action("vbar")
    modules = {"comfy": comfy,
               "comfy.memory_management": comfy.memory_management,
               "comfy.model_prefetch": comfy.model_prefetch,
               "comfy.model_management": comfy.model_management,
               "comfy_aimdo": aimdo_mod,
               "comfy_aimdo.model_vbar": aimdo_mod.model_vbar}
    old = {k: sys.modules.get(k) for k in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class AimdOBoundaryTests(unittest.TestCase):
    @staticmethod
    def cleanup():
        log = types.SimpleNamespace(info=lambda *a, **kw: None,
                                    warning=lambda *a, **kw: None)
        scope = {"_LOG": log, "comfy": sys.modules["comfy"]}
        exec(compile(ast.Module(body=[_function("_cleanup_full_batch_aimdo_between_clips")],
                                type_ignores=[]), "extender.py", "exec"), scope)
        return scope["_cleanup_full_batch_aimdo_between_clips"]

    def test_aimdo_calls_all_three_in_comfyui_order(self):
        events = []
        with _comfy_modules(events):
            self.cleanup()("Ref2VA Motion ON", 2)
        self.assertEqual(events, ["prefetch", "cast", "vbar"])

    def test_aimdo_disabled_skips_cleanup(self):
        events = []
        with _comfy_modules(events, aimdo=False):
            self.cleanup()("FL2VA", 1)
        self.assertEqual(events, [])

    def test_prefetch_failure_does_not_skip_remaining_purges(self):
        events = []
        with _comfy_modules(events, fail_on="prefetch"):
            self.cleanup()("Ref2VA Motion OFF", 0)
        self.assertEqual(events, ["prefetch", "cast", "vbar"])

    def test_cast_failure_does_not_skip_watermark_reset(self):
        events = []
        with _comfy_modules(events, fail_on="cast"):
            self.cleanup()("Ref2VA Motion ON", 0)
        self.assertEqual(events, ["prefetch", "cast", "vbar"])

    def test_helper_does_not_ask_for_model_unload_or_cuda_cache_clear(self):
        source = ast.unparse(_function("_cleanup_full_batch_aimdo_between_clips"))
        for term in ("unload_all_models", "unload_model_and_clones", "empty_cache", "gc.collect"):
            self.assertNotIn(term + "(", source)

    def test_called_after_cache_in_both_main_full_batch_modes(self):
        source = (ROOT / "extender.py").read_text(encoding="utf-8")
        for cache_name, mode in (("cache_full_batch_ref2va_segment", "Ref2VA Motion ON"),
                                 ("cache_full_batch_fl2va_plan", "FL2VA")):
            calls = [n for n in ast.walk(EXTENDER) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == cache_name]
            self.assertEqual(len(calls), 2, (cache_name, len(calls)))
            mode_calls = [n for n in ast.walk(EXTENDER) if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Name)
                          and n.func.id == "_cleanup_full_batch_aimdo_between_clips"
                          and n.args and isinstance(n.args[0], ast.Constant)
                          and n.args[0].value == mode]
            self.assertEqual(len(mode_calls), 2, (mode, len(mode_calls)))
            # Each cache-completion call in the same branch is followed by cleanup,
            # not by a new sampler call or an early continue.
            for cache in calls:
                self.assertTrue(any(cache.lineno < clean.lineno <= cache.end_lineno + 20
                                    for clean in mode_calls), (cache_name, cache.lineno))
        # The cleanup call is never part of the sampling helper.
        self.assertNotIn("_cleanup_full_batch_aimdo_between_clips", ast.unparse(_function("_sample_h3")))

    def test_called_after_cache_for_ref2va_motion_off(self):
        caches = [n for n in ast.walk(INDEPENDENT) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Name) and n.func.id == "cache_full_batch_plan"]
        purges = [n for n in ast.walk(INDEPENDENT) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)
                  and n.func.attr == "_cleanup_full_batch_aimdo_between_clips"]
        self.assertEqual(len(caches), 2)
        self.assertEqual(len(purges), 2)
        for cache in caches:
            self.assertTrue(any(cache.lineno < call.lineno <= cache.end_lineno + 10
                                for call in purges))

    def test_no_new_queue_mechanism_or_auto_validation(self):
        code = ast.unparse(_function("_cleanup_full_batch_aimdo_between_clips"))
        self.assertNotIn("prompt_queue", code)
        self.assertNotIn("validate", code)


if __name__ == "__main__":
    unittest.main()
