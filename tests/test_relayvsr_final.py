"""Isolated checks for the optional post-Final-Decode RelayVSR DEV wiring."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_relay():
    # No ComfyUI or CUDA needed: these are pure helpers and mocked processing.
    pkg = types.ModuleType("test_relay_pkg")
    pkg.__path__ = [str(ROOT)]
    sys.modules[pkg.__name__] = pkg
    spec = importlib.util.spec_from_file_location(
        "test_relay_pkg.relayvsr_final", ROOT / "relayvsr_final.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class RelayIntegrationTests(unittest.TestCase):
    def test_no_changes_to_original_sampling_and_default_off(self):
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                    and n.name == "MiniMaxH3MotionContextDiskFinalDecode")
        fn = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "INPUT_TYPES")
        fn.decorator_list = []
        namespace = {"CACHE_TYPE": "CACHE"}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "inputs", "exec"), namespace)
        required = namespace["INPUT_TYPES"](None)["required"]
        self.assertEqual(list(required)[-4:-2], ["relayvsr_x2", "relayvsr_detail"])
        self.assertIs(required["relayvsr_x2"][1]["default"], False)
        self.assertEqual(required["relayvsr_detail"][1]["default"], 50)
        self.assertEqual(required["relayvsr_detail"][1]["min"], 0)
        self.assertEqual(required["relayvsr_detail"][1]["max"], 100)
        src = (ROOT / "motion_context_disk.py").read_text()
        self.assertIn("if not enabled:", src)
        self.assertIn("if not relay_requested:", src)
        self.assertIn("_clear_relay_cache_after_disabled_decode(data_path, unique_id)", src)
        self.assertIn("_relay_preview_temp_path", src)
        self.assertIn('result["ui"]["h3_relay_video"]', src)
        self.assertIn('"relay_source_path": str(output_path)', (ROOT / "fl2va_engine.py").read_text())

    def test_native_flash_vae_loader_preserves_upscale_metadata(self):
        # Regression for ComfyUI VAE.__init__ rejecting `sd_path`.
        tree = ast.parse((ROOT / "relayvsr_final.py").read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_make_relay_video")
        call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "VAE")
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        self.assertEqual(set(kwargs), {"sd", "metadata"})
        self.assertIsInstance(kwargs["sd"], ast.Name)
        self.assertIsInstance(kwargs["metadata"], ast.Name)
        loader = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute)
                      and n.func.attr == "load_torch_file")
        self.assertTrue(any(kw.arg == "return_metadata"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True for kw in loader.keywords))
        self.assertTrue(any(isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Attribute)
                            and n.func.attr == "throw_exception_if_invalid"
                            for n in ast.walk(fn)))

    def test_content_based_cache_reuse_and_invalidation(self):
        r = load_relay()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "finished.mp4"
            source.write_bytes(b"original-finished-h3-video")
            data_path = folder / "chain.h3cache"
            fake_model = folder / "weights.safetensors"
            fake_model.write_bytes(b"test weights")
            calls = []

            def fake_run(source, output, models, ffmpeg, detail=0.5, **kwargs):
                calls.append((source, output, detail))
                output.write_bytes(b"upscaled-video-" + source.read_bytes())

            disk = types.ModuleType("test_relay_pkg.motion_context_disk")
            disk._embed_final_metadata_in_place = lambda *a, **k: None
            sys.modules[disk.__name__] = disk
            with mock.patch.object(r, "_find_or_download", return_value=fake_model), \
                 mock.patch.object(r, "_make_relay_video", side_effect=fake_run), \
                 mock.patch.object(r, "free_vram_for_relay") as free:
                a, reused_a = r.upscale_finished_video(source, data_path, "ffmpeg")
                b, reused_b = r.upscale_finished_video(source, data_path, "ffmpeg")
                self.assertEqual(a, b)
                self.assertFalse(reused_a)
                self.assertTrue(reused_b)
                self.assertEqual(len(calls), 1)
                source.write_bytes(b"edited-finished-h3-video")
                c, reused_c = r.upscale_finished_video(source, data_path, "ffmpeg")
                self.assertFalse(reused_c)
                self.assertEqual(len(calls), 2)
                self.assertIn(b"edited", c.read_bytes())
                self.assertEqual(free.call_count, 4)  # preflight + finally after each run
                self.assertEqual([c[2] for c in calls], [0.5, 0.5])
                # Detail changes invalidate ONLY RelayVSR cache; the H3 source is untouched.
                e, reused_e = r.upscale_finished_video(source, data_path, "ffmpeg", detail=0.8)
                self.assertFalse(reused_e)
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[-1][2], 0.8)
                f, reused_f = r.upscale_finished_video(source, data_path, "ffmpeg", detail=0.8)
                self.assertTrue(reused_f)
                self.assertEqual(len(calls), 3)
                self.assertEqual(source.read_bytes(), b"edited-finished-h3-video")

    def test_restart_restores_persistent_upscale_and_rejects_stale_cache(self):
        import logging
        import os
        import shutil
        import uuid
        import time
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text())
        names = ("_relay_preview_temp_path", "_restore_relay_preview_item")
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        self.assertEqual(len(selected), 2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            preview_folder = folder / "temp"
            data_path = folder / "chain.h3cache"
            relay_video = folder / "chain.relayvsr_x2.mp4"
            relay_meta = folder / "chain.relayvsr_x2.json"
            h3_manifest = {"segments": [{"clip_id": "one", "frames": 22}], "fps": 24}
            data_path.write_bytes(b'valid H3 latent cache')
            relay_video.write_bytes(b'existing upscale with audio')
            r = load_relay()
            source = folder / 'source.mp4'
            source.write_bytes(b'original video')
            state = r._h3_cache_identity(data_path, h3_manifest)
            relay_meta.write_text(json.dumps({
                'format': 1, 'source_sha256': r._source_digest(source),
                'detail': 0.5, 'h3_state': state,
            }))
            pkg = types.ModuleType('restart_relay_pkg')
            pkg.__path__ = []
            relay_module = types.ModuleType('restart_relay_pkg.relayvsr_final')
            relay_module.relay_cache_is_current = r.relay_cache_is_current
            self.addCleanup(lambda: sys.modules.pop('restart_relay_pkg.relayvsr_final', None))
            self.addCleanup(lambda: sys.modules.pop('restart_relay_pkg', None))
            sys.modules[pkg.__name__] = pkg
            sys.modules[relay_module.__name__] = relay_module
            namespace = {
                '__name__': 'restart_relay_pkg.restore',
                '__package__': 'restart_relay_pkg',
                'Path': Path, 'json': json, 'os': os, 'shutil': shutil,
                'uuid': uuid, 'time': time, '_LOG': logging.getLogger('h3_relay_test'),
                '_preview_temp_root': lambda: preview_folder,
                '_safe_name': str,
                '_comfy_media_item': lambda path, fps, kind: {
                    'filename': Path(path).name, 'fps': fps, 'type': kind,
                },
            }
            exec(compile(ast.Module(body=selected, type_ignores=[]), 'restore', 'exec'), namespace)
            restore = namespace['_restore_relay_preview_item']
            result = restore('abc', 24, data_path, h3_manifest)
            self.assertEqual(result['type'], 'temp')
            self.assertEqual((preview_folder/result['filename']).read_bytes(), relay_video.read_bytes())
            shutil.rmtree(preview_folder)
            result = restore('abc', 24, data_path, h3_manifest)
            self.assertEqual((preview_folder/result['filename']).read_bytes(), relay_video.read_bytes())
            # Even if the sidecar is newer than the changed H3 project, it must
            # NOT bring back an upscale from an earlier render.
            data_path.write_bytes(b'another H3 latent')
            self.assertIsNone(restore('abc', 24, data_path, h3_manifest))
            data_path.write_bytes(b'valid H3 latent cache')
            relay_meta.write_text('{invalid')
            self.assertIsNone(restore('abc', 24, data_path, h3_manifest))

    def test_disabled_final_decode_deletes_only_project_relay_cache(self):
        import logging
        import re
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text())
        names = ("_clear_relay_cache_after_disabled_decode", "_finish_with_optional_relay")
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        self.assertEqual(len(selected), 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preview_root = root / "temp"
            preview_root.mkdir()
            data_path = root / "chainA.h3cache"
            cache_video = root / "chainA.relayvsr_x2.mp4"
            cache_meta = root / "chainA.relayvsr_x2.json"
            other_video = root / "chainB.relayvsr_x2.mp4"
            h3_cache = root / "chainA.h3cache"
            output = root / "output" / "finished_RelayVSR_x2.mp4"
            output.parent.mkdir()
            output.write_bytes(b"user export must survive")
            other_video.write_bytes(b"other project")
            h3_cache.write_bytes(b"H3 latents")
            cache_video.write_bytes(b"temporary Relay cache")
            cache_meta.write_text('{"format": 1}', encoding="utf-8")
            temp_slots = [preview_root / f"h3_motion_preview_42_relay_{i}.mp4" for i in range(3)]
            for slot in temp_slots:
                slot.write_bytes(b"browser temp preview")
            other_temp = preview_root / "h3_motion_preview_43_relay_0.mp4"
            other_temp.write_bytes(b"different Final Decode")
            namespace = {
                "Path": Path,
                "_preview_temp_root": lambda: preview_root,
                "_safe_name": str,
                "_LOG": logging.getLogger("relay_cleanup_test"),
            }
            exec(compile(ast.Module(body=selected, type_ignores=[]), "relay_cleanup", "exec"), namespace)
            finish = namespace["_finish_with_optional_relay"]
            result = {"ui": {"h3_preview_info": []}, "result": (None, None)}
            args = {"data_path": data_path, "unique_id": "42", "fps": 24,
                    "workflow": None, "prompt": None}
            # Relay ON but no finished clip: preserve the existing cache.
            returned = finish(result, enabled=False, relay_requested=True, **args)
            self.assertIs(returned, result)
            self.assertTrue(cache_video.exists())
            self.assertTrue(cache_meta.exists())
            # Relay explicitly OFF after successful decode: clean only Relay cache.
            returned = finish(result, enabled=False, relay_requested=False, **args)
            self.assertIs(returned, result)
            self.assertFalse(cache_video.exists())
            self.assertFalse(cache_meta.exists())
            self.assertTrue(all(not x.exists() for x in temp_slots))
            self.assertEqual(other_video.read_bytes(), b"other project")
            self.assertEqual(other_temp.read_bytes(), b"different Final Decode")
            self.assertEqual(h3_cache.read_bytes(), b"H3 latents")
            self.assertEqual(output.read_bytes(), b"user export must survive")
            # Repeated cleanup is safe and idempotent.
            finish(result, enabled=False, relay_requested=False, **args)

    def test_restoration_obeys_relay_widget(self):
        js = (ROOT / "web/live_preview.js").read_text()
        py = (ROOT / "motion_context_disk.py").read_text()
        self.assertIn('getWidget(node, "relayvsr_x2")?.value', js)
        self.assertIn('params.set("relay_enabled", relayEnabled ? "true" : "false")', js)
        self.assertIn('relay_enabled = _request_bool(request.query.get("relay_enabled"), False)', py)
        self.assertIn('if relay_enabled and (not face_enabled or (face is not None and relay_matches_face(data_path, face))) else None', py)
        self.assertEqual(py.count('relay_requested=bool(relayvsr_x2)'), 4)

    def test_preview_toggle_and_save_are_guarded(self):
        js = (ROOT / "web/live_preview.js").read_text()
        py = (ROOT / "motion_context_disk.py").read_text()
        self.assertIn("function applyPreviewVariant", js)
        self.assertIn('state.colorTimeline = wanted !== "original" ? []', js)
        self.assertIn('relay_preview = bool(re.fullmatch(', py)
        self.assertIn("if owner_id and not relay_preview:", py)


if __name__ == "__main__":
    unittest.main()
