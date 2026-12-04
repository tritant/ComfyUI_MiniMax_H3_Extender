"""CPU-only regression tests for the targeted ComfyUI pre-Refine offload.

No GPU, ComfyUI installation or H3 checkpoints required.
"""
import ast
from pathlib import Path
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))


def function(name):
    return next(node for node in SRC.body if isinstance(node, ast.FunctionDef) and node.name == name)


class Patcher:
    def __init__(self, name, group=None, additional=None):
        cls = type(name, (), {})
        self.model = cls()
        self.clone_base_uuid = group
        self._additional = additional or []

    def get_nested_additional_models(self):
        return self._additional


class ModelManager:
    def __init__(self, models):
        self.models = models
        self.unloaded = []

    def loaded_models(self):
        return list(self.models)

    def unload_model_and_clones(self, patcher, *, unload_additional_models):
        assert not unload_additional_models
        self.unloaded.append(patcher)
        group = patcher.clone_base_uuid
        self.models = [p for p in self.models if p is not patcher and
                       (group is None or p.clone_base_uuid != group)]


class PreRefineOffloadTests(unittest.TestCase):
    def engine(self, manager):
        namespace = {"comfy": types.SimpleNamespace(model_management=manager),
                     "_LOG": types.SimpleNamespace(info=lambda *args: None)}
        exec(compile(ast.Module(body=[function("_release_models_before_refine")], type_ignores=[]),
                     "extender.py", "exec"), namespace)
        return namespace["_release_models_before_refine"]

    def test_selectively_offloads_vae_and_text_encoder_not_diffusion_model(self):
        h3 = Patcher("MiniMaxH3", "H3")
        cloned_h3 = Patcher("MiniMaxH3", "H3")
        vae = Patcher("MiniMaxH3VideoVAE", "VAE")
        audio_vae = Patcher("MiniMaxH3AudioVAE", "AUDIO")
        te = Patcher("MiniMaxH3TEModel_", "TEXT")
        other = Patcher("UnrelatedModel", "OTHER")
        mm = ModelManager([h3, cloned_h3, vae, audio_vae, te, other])
        self.engine(mm)(h3)
        self.assertEqual(mm.unloaded, [vae, audio_vae, te])
        self.assertEqual(mm.models, [h3, cloned_h3, other])

    def test_protect_h3_clones_and_nested_patches(self):
        attached = Patcher("MiniMaxH3TEModel_", "ATTACHED")
        attached_clone = Patcher("MiniMaxH3TEModel_", "ATTACHED")
        active = Patcher("MiniMaxH3", "H3", [attached])
        fake_clone = Patcher("MiniMaxH3VideoVAE", "H3")
        extra = Patcher("MiniMaxH3VideoVAE", "EXTRA")
        mm = ModelManager([active, attached, attached_clone, fake_clone, extra])
        self.engine(mm)(active)
        self.assertEqual(mm.unloaded, [extra])

    def test_same_offload_group_unloaded_once(self):
        h3 = Patcher("MiniMaxH3", "H3")
        te = Patcher("MiniMaxH3TEModel_", "TE")
        te_clone = Patcher("MiniMaxH3TEModel_", "TE")
        mm = ModelManager([te, te_clone])
        self.engine(mm)(h3)
        self.assertEqual(mm.unloaded, [te])

    def test_no_op_if_comfyui_inventory_api_unavailable(self):
        manager = types.SimpleNamespace(unload_model_and_clones=lambda *a, **k: None)
        self.engine(manager)(Patcher("MiniMaxH3", "H3"))

    def test_invoked_only_after_conditioning_both_refine_paths(self):
        for name in ("_refine_ref2va_sample", "_refine_fl2va_sample"):
            body = function(name).body
            calls = [n for n in ast.walk(function(name)) if isinstance(n, ast.Call) and
                     isinstance(n.func, ast.Name)]
            counts = {key: sum(n.func.id == key for n in calls)
                      for key in ("_release_models_before_refine", "_sample_h3", "upscale_for_refine")}
            self.assertEqual(counts, {"_release_models_before_refine": 1,
                                      "_sample_h3": 1, "upscale_for_refine": 1})
            call_names = [n.value.func.id for n in body if isinstance(n, ast.Expr) and
                          isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)]
            self.assertEqual(call_names[-1], "_release_models_before_refine")
            by_name = {n.func.id: n.lineno for n in calls}
            conditioning = "_make_ref2va_conditioning" if name == "_refine_ref2va_sample" else "make_fl2va_conditioning"
            self.assertLess(by_name["upscale_for_refine"], by_name[conditioning])
            self.assertLess(by_name[conditioning], by_name["_release_models_before_refine"])
            self.assertLess(by_name["_release_models_before_refine"], by_name["_sample_h3"])

    def test_not_added_to_first_pass_or_other_sampling(self):
        self.assertNotIn("_release_models_before_refine", ast.unparse(function("_sample_h3")))
        self.assertNotIn("_release_models_before_refine", ast.unparse(function("_make_ref2va_conditioning")))


if __name__ == "__main__":
    unittest.main()
