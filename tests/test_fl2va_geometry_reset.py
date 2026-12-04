"""Regression: an empty FL2VA logical cache must not retain stale latent geometry."""
import ast
import copy
from pathlib import Path
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _function(name):
    tree = ast.parse((ROOT / "fl2va_engine.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node = copy.deepcopy(node)
            node.body = [stmt for stmt in node.body if not isinstance(stmt, ast.ImportFrom)]
            ast.fix_missing_locations(node)
            return node
    raise AssertionError(f"missing function {name}")


class Fl2vaGeometryReset(unittest.TestCase):
    def test_drop_all_segments_clears_geometry(self):
        initial = {
            "geometry": {"video_h": 78, "video_w": 50},
            "segments": [{"clip_id": "clip-a", "frames": 121, "trim_frames": 0}],
        }
        written = {}
        ns = {
            "sync_fl2va_manifest": lambda *_args: (Path("cache.bin"), Path("chain.json"), copy.deepcopy(initial)),
            "_invalidate_plan_video_cache": lambda *_args: None,
            "_invalidate_derived_preview": lambda _p, m: dict(m),
            "_final_frame_count": lambda segs: 0 if not segs else 121,
            "_write_json_atomic": lambda _p, m: written.update(copy.deepcopy(m)),
            "time": types.SimpleNamespace(time=lambda: 1.0),
        }
        node = _function("drop_fl2va_cached_ids")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "drop_fl2va_cached_ids", "exec"), ns)
        _data, _manifest_path, result = ns["drop_fl2va_cached_ids"]("owner", 24.0, ["clip-a"], ["clip-a"])
        self.assertEqual(result["segments"], [])
        self.assertIsNone(result["geometry"])
        self.assertIsNone(written["geometry"])

    def test_sync_to_no_cached_segments_clears_geometry(self):
        initial = {
            "geometry": {"video_h": 78, "video_w": 50},
            "segments": [{"clip_id": "old", "frames": 121, "trim_frames": 0}],
        }
        written = {}
        ns = {
            "cache_owner_id": lambda owner: owner,
            "_manifest_for_first": lambda *_args: (Path("cache.bin"), Path("chain.json"), copy.deepcopy(initial)),
            "_cleanup_plan_video_cache": lambda *_args: None,
            "_invalidate_derived_preview": lambda _p, m: dict(m),
            "_final_frame_count": lambda segs: 0 if not segs else 121,
            "_write_json_atomic": lambda _p, m: written.update(copy.deepcopy(m)),
            "time": types.SimpleNamespace(time=lambda: 1.0),
        }
        node = _function("sync_fl2va_manifest")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "sync_fl2va_manifest", "exec"), ns)
        _data, _manifest_path, result = ns["sync_fl2va_manifest"]("owner", 24.0, ["new"])
        self.assertEqual(result["segments"], [])
        self.assertIsNone(result["geometry"])
        self.assertIsNone(written["geometry"])


if __name__ == "__main__":
    unittest.main()
