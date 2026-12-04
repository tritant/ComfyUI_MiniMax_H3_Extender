"""CPU-only structural tests for v2.9.1 Continue Existing Video."""
import ast
import json
import hashlib
import math
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_functions(filename, names, ns):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), ns)
    return tree


class ContinueExistingVideo(unittest.TestCase):
    def setUp(self):
        self.ns = {
            "json": json,
            "hashlib": hashlib,
            "os": os,
            "Path": Path,
            "folder_paths": None,
            "_probe_media_file": lambda path, kind: {},
            "CONTINUE_VIDEO_VERSION": 1,
            "MAX_RESOLUTION": 4096,
            "CANVAS_MULTIPLE": 32,
            "DEFAULT_MEGAPIXELS": 0.40,
            "math": math,
            "_normalize_generation_mode": lambda value: "fl2va" if str(value) == "fl2va" else "ref2va",
            "_ref_id_is_safe": lambda value: len(str(value or "")) == 64 and all(c in "0123456789abcdef" for c in str(value or "").lower()),
        }
        load_functions(
            "extender.py",
            {
                "_normalize_media_descriptor",
                "_resolve_continue_video_selected_file",
                "_probe_continue_video_file",
                "_continue_video_from_state",
                "_continue_resize_from_state",
                "_manual_effective_resolution",
                "_auto_resolution_from_dimensions",
                "_continue_target_resolution",
                "_continue_head_guide_conditioning",
                "_state_json",
                "_validate_continue_source_file_geometry",
                "_validate_continue_working_geometry",
                "_validate_continue_source_geometry",
            },
            self.ns,
        )

    def descriptor(self):
        return {
            "id": "a" * 64,
            "kind": "video",
            "original_name": "source.mp4",
            "duration": 12.5,
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "frame_count": 375,
            "has_audio": True,
            "video_codec": "h264",
            "audio_codec": "aac",
        }

    def test_state_roundtrip_keeps_clip0_descriptor_and_resize(self):
        resize = {"mode": "auto", "megapixels": 0.9, "width": 1280, "height": 720}
        raw = self.ns["_state_json"](
            [{"id": "clip_1"}],
            generation_mode="ref2va",
            motion_context=True,
            continue_existing_video=self.descriptor(),
            continue_video_resize=resize,
        )
        payload = json.loads(raw)
        self.assertEqual(payload["version"], 2)
        self.assertEqual(payload["continue_existing_video"]["id"], "a" * 64)
        self.assertEqual(payload["continue_existing_video"]["width"], 1280)
        self.assertEqual(payload["continue_existing_video"]["height"], 720)
        self.assertEqual(payload["continue_video_resize"]["mode"], "auto")
        self.assertAlmostEqual(payload["continue_video_resize"]["megapixels"], 0.9)
        restored = self.ns["_continue_video_from_state"](raw)
        self.assertEqual(restored["original_name"], "source.mp4")
        self.assertEqual(restored["frame_count"], 375)
        self.assertTrue(restored["has_audio"])
        self.assertEqual(self.ns["_continue_resize_from_state"](raw)["mode"], "auto")

    def test_source_can_be_incompatible_when_working_copy_is_resized(self):
        source = self.descriptor()
        source["width"] = 1920
        source["height"] = 1080
        self.assertEqual(
            self.ns["_validate_continue_source_file_geometry"](source),
            (1920, 1080),
        )
        with self.assertRaisesRegex(ValueError, "Auto / MP or Manual"):
            self.ns["_continue_target_resolution"](source, {"mode": "original"})
        auto_w, auto_h, mode = self.ns["_continue_target_resolution"](
            source, {"mode": "auto", "megapixels": 0.9}
        )
        self.assertEqual(mode, "auto")
        self.assertEqual(auto_w % 32, 0)
        self.assertEqual(auto_h % 32, 0)
        manual_w, manual_h, mode = self.ns["_continue_target_resolution"](
            source, {"mode": "manual", "width": 1280, "height": 720}
        )
        self.assertEqual((manual_w, manual_h, mode), (1280, 704, "manual"))

    def test_project_import_preserves_clip0_in_normalized_state(self):
        tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_import_project_archive")
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_state_json"]
        self.assertTrue(calls)
        self.assertTrue(any(
            any(k.arg == "continue_existing_video" for k in call.keywords)
            for call in calls
        ))
        self.assertTrue(any(
            any(k.arg == "continue_video_resize" for k in call.keywords)
            for call in calls
        ))

    def test_normalization_combines_resize_and_fps_in_one_ffmpeg_pass(self):
        source = (ROOT / "extender.py").read_text(encoding="utf-8")
        start = source.index("def _normalize_continue_source")
        end = source.index("\ndef _decode_continue_tail_frames", start)
        body = source[start:end]
        self.assertIn('f"fps={FPS}"', body)
        self.assertIn('f"scale={width}:{height}:flags=lanczos,fps={FPS}"', body)
        self.assertIn("libx264", body)
        self.assertIn("source_width == width and source_height == height", body)


    def test_clip0_bootstrap_uses_one_head_guide_and_preserves_audio_context(self):
        class FakeGuide:
            ndim = 5

        guide = FakeGuide()
        original_keyframe = {"resolved_frame_index": 99, "latent": "existing"}
        audio_keyframe = {"resolved_frame_index": -2.0, "audio_latent": "audio"}
        motion_video_a = {"resolved_frame_index": 0, "latent": "motion-a"}
        motion_video_b = {"resolved_frame_index": 4, "latent": "motion-b"}
        compat_audio_ref = {"kind": "audio", "audio_latent": "compat-audio"}
        base = [["cond", {"minimax_keyframes": [original_keyframe], "keep": 1}]]
        motion = [["cond", {
            "minimax_keyframes": [motion_video_a, motion_video_b, audio_keyframe],
            "minimax_refs": [compat_audio_ref],
            "minimax_frame_count": 124,
        }]]

        out = self.ns["_continue_head_guide_conditioning"](base, motion, guide)
        meta = out[0][1]
        self.assertEqual(meta["minimax_keyframes"][0], original_keyframe)
        self.assertIs(meta["minimax_keyframes"][1]["latent"], guide)
        self.assertEqual(meta["minimax_keyframes"][1]["resolved_frame_index"], 0)
        self.assertEqual(meta["minimax_keyframes"][2], audio_keyframe)
        self.assertEqual(len(meta["minimax_keyframes"]), 3)
        self.assertEqual(meta["minimax_refs"], [compat_audio_ref])
        self.assertEqual(meta["minimax_frame_count"], 124)

    def test_clip0_sampling_path_replaces_synthetic_video_motion_with_head_guide(self):
        source = (ROOT / "extender.py").read_text(encoding="utf-8")
        self.assertIn('"Encoding Clip 0 head guide"', source)
        self.assertIn('source_context, source_guide_latent = _build_continue_context_latent(', source)
        self.assertIn('positive = _continue_head_guide_conditioning(', source)
        self.assertIn('"head guide at frame 0; preserved %d audio latent steps; trim=%d"', source)
        # Generated Clip 2+ must keep the pre-existing latent Motion Context path.
        self.assertIn('if i > 0:', source)
        self.assertIn('previous_proxy,', source)

    def test_final_decode_prepends_source_for_preview_and_final(self):
        source = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        self.assertIn("_ensure_source_preview_video", source)
        self.assertIn("final_video_inputs.insert(0", source)
        self.assertIn("source_segment_path=source_final_segment", source)
        self.assertIn("source_meta=source_meta", source)

    def test_fl2va_final_decode_keeps_clip0_when_interrupt_trims_plan_list(self):
        source = (ROOT / "fl2va_engine.py").read_text(encoding="utf-8")
        self.assertIn("video_input_count = int(snapshot_count) + (1 if source_preview_path is not None else 0)", source)
        self.assertIn("video_inputs = video_inputs[:video_input_count]", source)

    def test_frontend_probe_is_metadata_only_and_does_not_copy_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            source.write_bytes(b"metadata-probe-only")

            class FakeFolderPaths:
                @staticmethod
                def get_annotated_filepath(value):
                    self.assertEqual(value, "source.mp4")
                    return str(source)

                @staticmethod
                def get_input_directory():
                    return str(root)

            self.ns["folder_paths"] = FakeFolderPaths
            self.ns["_probe_media_file"] = lambda path, kind: {
                "duration": 3.0,
                "width": 1280,
                "height": 720,
                "fps": 30.0,
                "frame_count": 90,
                "has_audio": True,
                "video_codec": "h264",
                "audio_codec": "aac",
            }
            descriptor = self.ns["_probe_continue_video_file"]("source.mp4")
            self.assertEqual(descriptor["original_name"], "source.mp4")
            self.assertEqual(descriptor["width"], 1280)
            self.assertEqual(descriptor["height"], 720)
            self.assertEqual(descriptor["fps"], 30.0)
            self.assertEqual(len(descriptor["id"]), 64)
            # Probe must leave the original as the only file on disk.
            self.assertEqual([item.name for item in root.iterdir()], ["source.mp4"])


    def test_frame_picker_source_resolver_stays_inside_input_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "folder" / "source.mp4"
            source.parent.mkdir()
            source.write_bytes(b"video")
            outside = root.parent / "outside-source.mp4"
            outside.write_bytes(b"outside")

            class FakeFolderPaths:
                @staticmethod
                def get_annotated_filepath(value):
                    return str(source if value == "folder/source.mp4" else outside)

                @staticmethod
                def get_input_directory():
                    return str(root)

            self.ns["folder_paths"] = FakeFolderPaths
            resolved = self.ns["_resolve_continue_video_selected_file"]("folder/source.mp4")
            self.assertEqual(resolved, source.resolve())
            with self.assertRaisesRegex(ValueError, "inside ComfyUI input directory"):
                self.ns["_resolve_continue_video_selected_file"]("../outside-source.mp4")
            outside.unlink(missing_ok=True)

    def test_ui_hides_global_resolution_and_exposes_clip0_resize(self):
        source = (ROOT / "web" / "extender.js").read_text(encoding="utf-8")
        backend = (ROOT / "extender.py").read_text(encoding="utf-8")
        self.assertIn("CLIP 0 — EXISTING VIDEO", source)
        self.assertIn("data-h3-hide-resolution-widgets", source)
        self.assertIn("Working resize", source)
        self.assertIn("Auto / MP", source)
        self.assertIn("Original size is not H3-compatible", source)
        self.assertIn("continue_video_resize", source)
        self.assertIn('"continue_existing_video": (', backend)
        self.assertIn('"VIDEO"', backend)
        self.assertIn('/h3_extender/continue_video/probe', source)
        self.assertIn('/h3_extender/continue_video/probe', backend)
        self.assertIn('Choose Ref', source)
        self.assertIn('openClip0ReferencePicker', source)
        self.assertIn('/h3_extender/continue_video/source', source)
        self.assertIn('/h3_extender/continue_video/source', backend)
        self.assertIn('Use frame as Ref', source)
        self.assertIn('continueVideoUpstreamSelection', source)
        self.assertIn('applyExecutedContinueVideoDescriptor(runtime, info)', source)
        self.assertIn('const sourceLocked = Boolean(activeContinueVideoDescriptor(runtime));', source)
        self.assertNotIn('continueVideoButton.textContent = "Continue Video"', source)
        self.assertIn('/h3_extender/continue_video/invalidate_modes', source)
        self.assertIn('invalidateAllGeneratedStateForContinueModeSwitch', source)
        self.assertIn('connecting a VIDEO never changes generation mode by itself', source)
        self.assertNotIn("Disconnect continue_existing_video before switching generation mode.", source)
        self.assertNotIn("ensureContinueVideoCompatibleModeState", source)
        self.assertNotIn("forceContinueVideoCompatibleMode", source)
        self.assertIn("runtime.continueVideoSocketConnected || activeContinueVideoDescriptor(runtime)", source)
        # Backend accepts Clip 0 in all three execution paths.
        self.assertNotIn("available only in Ref2VA with Motion Context ON", backend)
        self.assertIn("_prepare_continue_source_random_access(", backend)
        self.assertIn("Clip 0 -> Clip 1 (FL2VA)", backend)
        independent = (ROOT / "ref2va_independent.py").read_text(encoding="utf-8")
        self.assertIn("Clip 0 -> Clip 1 (Motion OFF)", independent)


if __name__ == "__main__":
    unittest.main()
