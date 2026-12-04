"""Regression checks for restored resolution invalidation in the v4 beta.

AST-load the pure helpers so these tests do not require a ComfyUI installation.
"""
import ast
import shutil
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
FUNCS = {node.name: node for node in SOURCE.body if isinstance(node, ast.FunctionDef)}
NAMES = (
    "_resolution_from_manifest", "_base_resolution_from_manifest",
    "_resolution_cache_needs_reset", "_reset_generated_cache_for_resolution",
)
NS = {"Path": Path, "shutil": shutil, "time": time}
exec(compile(ast.Module(body=[FUNCS[n] for n in NAMES], type_ignores=[]), "extender-cache-reset", "exec"), NS)


class TestResolutionCacheReset(unittest.TestCase):
    def manifest(self):
        return {
            "geometry": {"video_w": 96, "video_h": 96},
            "base_resolution": {"width": 1024, "height": 1024},
            "refine_mode": {"enabled": True, "scale": 1.5, "denoise": 0.25},
            "segments": [{"clip_id": "a", "computed": True}, {"clip_id": "b", "validated": True}],
        }

    def incompatible(self, manifest, base_w=1024, base_h=1024, final_w=1536, final_h=1536,
                     enabled=True, scale=1.5):
        return NS["_resolution_cache_needs_reset"](
            manifest, base_w, base_h, final_w, final_h, enabled, scale)

    def test_same_resolution_preserves_cache(self):
        self.assertFalse(self.incompatible(self.manifest()))

    def test_base_resolution_edit_invalidates_all(self):
        # Even if the final size happens to be unchanged after rounding.
        self.assertTrue(self.incompatible(self.manifest(), base_w=960))
        self.assertTrue(self.incompatible(self.manifest(), final_w=1472))

    def test_refine_toggle_and_scale_invalidate_all(self):
        self.assertTrue(self.incompatible(self.manifest(), scale=1.4))
        self.assertTrue(self.incompatible(self.manifest(), enabled=False))

    def test_denoise_edit_does_not_invalidate_old_clips(self):
        manifest = self.manifest()
        manifest["refine_mode"]["denoise"] = 0.3
        self.assertFalse(self.incompatible(manifest))

    def test_no_generated_clips_no_reset(self):
        manifest = self.manifest()
        manifest["segments"] = []
        self.assertFalse(self.incompatible(manifest, base_w=672))

    def test_legacy_unrefined_cache(self):
        manifest = {"geometry": {"video_w": 64, "video_h": 64}, "segments": [{}]}
        self.assertFalse(self.incompatible(manifest, final_w=1024, final_h=1024, enabled=False))
        self.assertTrue(self.incompatible(manifest, final_w=1536, final_h=1536))

    def test_reset_drops_all_cache_and_derived_sidecars_but_keeps_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "chain.bin"
            manifest_path = Path(tmp) / "chain.json"
            sidecars = data.with_suffix(".fl2va.video")
            sidecars.mkdir()
            (sidecars / "clip_a.mp4").write_bytes(b"old-geometry")
            clips = [{"id": "a", "prompt": "A", "validated": True},
                     {"id": "b", "prompt": "B", "validated": True}]
            calls = []
            def truncate(path, mpath, manifest, index):
                calls.append(index)
                out = dict(manifest)
                out["segments"] = []
                out["geometry"] = None
                return out
            def write(mpath, manifest):
                calls.append((mpath, len(manifest["segments"])))
            NS["_truncate_chain"] = truncate
            NS["_write_json_atomic"] = write
            result = NS["_reset_generated_cache_for_resolution"](
                data, manifest_path, self.manifest(), clips, random_access=True)
            self.assertEqual(result["segments"], [])
            self.assertEqual(calls[0], 0)
            self.assertFalse(sidecars.exists())
            self.assertEqual([clip["validated"] for clip in clips], [False, False])
            self.assertEqual([clip["prompt"] for clip in clips], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
