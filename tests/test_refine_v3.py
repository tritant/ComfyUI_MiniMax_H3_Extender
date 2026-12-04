import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _function(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing {name} in {path}")


class RefineV3Regression(unittest.TestCase):
    def test_target_dimensions_scale_and_align(self):
        ns = {}
        node = _function("latent_upscaler.py", "target_dimensions")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "target_dimensions", "exec"), ns)
        self.assertEqual(ns["target_dimensions"](896, 576, 1.5), (1344, 864))
        w, h = ns["target_dimensions"](832, 480, 1.25)
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)

    def test_refine_off_signature_is_backward_compatible(self):
        ns = {}
        node = _function("extender.py", "_refine_settings_payload")
        # Function only needs torch/hashlib on the enabled path.
        exec(compile(ast.Module(body=[node], type_ignores=[]), "refine_payload", "exec"), ns)
        self.assertEqual(ns["_refine_settings_payload"](False, 1.5, 8, 0.3, None), {"enabled": False})

    def test_refine_steps_default_is_four(self):
        source = (ROOT / "extender.py").read_text(encoding="utf-8")
        block = source[source.index('"refine_steps": ('):source.index('"refine_denoise": (')]
        self.assertIn('{"default": 4, "min": 1, "max": 100, "step": 1}', block)
        self.assertNotIn('{"default": 8', block)

    def test_refine_widgets_are_appended_after_motion_context(self):
        source = (ROOT / "extender.py").read_text(encoding="utf-8")
        motion = source.index('"motion_context": (')
        enabled = source.index('"refine_enabled": (')
        scale = source.index('"refine_scale": (')
        steps = source.index('"refine_steps": (')
        denoise = source.index('"refine_denoise": (')
        self.assertTrue(motion < enabled < scale < steps < denoise)

    def test_no_pr83_draft_refine_sidecar_is_present(self):
        for name in ("extender.py", "motion_context_disk.py", "latent_refine_engine.py"):
            source = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn(".refine.h3cache", source)
            self.assertNotIn("refine_validated", source)

    def test_refine_refresh_uses_base_resolution_not_upscaled_cache_geometry(self):
        tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
        wanted = {"_resolution_from_manifest", "_base_resolution_from_manifest"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        ns = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "resolution_helpers", "exec"), ns)

        manifest = {
            "geometry": {"video_w": 50, "video_h": 78},
            "base_resolution": {"width": 672, "height": 1024},
            "refine_mode": {"enabled": True, "scale": 1.5},
        }
        self.assertEqual(ns["_resolution_from_manifest"](manifest), {"width": 800, "height": 1248})
        self.assertEqual(ns["_base_resolution_from_manifest"](manifest), {"width": 672, "height": 1024})

        legacy = {"geometry": {"video_w": 42, "video_h": 64}}
        self.assertEqual(ns["_base_resolution_from_manifest"](legacy), {"width": 672, "height": 1024})

    def test_cache_state_reports_base_resolution_when_refine_is_enabled(self):
        source = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        route = source[source.index('async def h3_extender_cache_state'):source.index('async def h3_extender_restored_preview')]
        self.assertIn('base_resolution = manifest.get("base_resolution")', route)
        self.assertIn('resolved_width = int(base_resolution.get("width", 0) or 0)', route)
        self.assertIn('resolved_height = int(base_resolution.get("height", 0) or 0)', route)


    def test_downloader_is_fixed_and_sha_verified(self):
        source = (ROOT / "latent_upscaler.py").read_text(encoding="utf-8")
        self.assertIn("LBH-123-AI/Minimax_h3_latent_Upscaler", source)
        self.assertIn("MODEL_SHA256", source)
        self.assertIn("os.replace(part, path)", source)
        self.assertNotIn("shell=True", source)


if __name__ == "__main__":
    unittest.main()
