"""CPU-only guards for optional Full-Batch individual clip export."""
import ast
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _function(filename, name):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    return next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


class IndividualClipExport(unittest.TestCase):
    def test_final_decode_option_is_appended_disabled_by_default(self):
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef)
            and n.name == "MiniMaxH3MotionContextDiskFinalDecode"
        )
        fn = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "INPUT_TYPES"
        )
        fn = ast.fix_missing_locations(ast.FunctionDef(
            name="INPUT_TYPES_TEST",
            args=fn.args,
            body=fn.body,
            decorator_list=[],
            returns=fn.returns,
            type_comment=fn.type_comment,
        ))
        ns = {"CACHE_TYPE": "CACHE"}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "schema", "exec"), ns)
        required = ns["INPUT_TYPES_TEST"](None)["required"]
        self.assertEqual(list(required)[-5:-2], ["save_individual_clips", "relayvsr_x2", "relayvsr_detail"])
        self.assertIs(required["relayvsr_x2"][1]["default"], False)
        self.assertIs(required["save_individual_clips"][1]["default"], False)


    def test_editor_output_is_appended_and_connection_is_detected_from_prompt(self):
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef)
            and n.name == "MiniMaxH3MotionContextDiskFinalDecode"
        )
        returns = next(
            n for n in cls.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "RETURN_TYPES" for t in n.targets)
        )
        ns = {}
        exec(compile(ast.Module(body=[returns], type_ignores=[]), "returns", "exec"), ns)
        self.assertEqual(ns["RETURN_TYPES"], ("VIDEO", "VIDEO_EDITOR_BATCH"))

        fn = _function("motion_context_disk.py", "_video_editor_output_connected")
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "connection", "exec"), ns)
        prompt = {
            "20": {"class_type": "VideoEditor", "inputs": {"extender_batch": ["10", 1]}},
        }
        self.assertTrue(ns["_video_editor_output_connected"](prompt, "10", 1))
        self.assertFalse(ns["_video_editor_output_connected"](prompt, "10", 0))
        self.assertFalse(ns["_video_editor_output_connected"]({}, "10", 1))

    def test_ref2va_and_fl2va_forward_optional_export_to_shared_final_path(self):
        for filename, function in [
            ("motion_context_disk.py", "export"),
            ("fl2va_engine.py", "export_fl2va_final"),
        ]:
            fn = _function(filename, function)
            text = ast.unparse(fn)
            self.assertIn("save_individual_clips", [arg.arg for arg in fn.args.args])
            self.assertIn("_export_final_from_exact_segment_caches", text)
            self.assertIn("editor_batch_requested", text)

    def test_pcm_writer_taps_exact_final_audio_during_single_assembly_pass(self):
        fn = _function("motion_context_disk.py", "_write_preview_pcm_audio")
        ns = {
            "Path": Path,
            "_load_cached_decoded_audio": lambda _data, desc: {
                "waveform": np.array(desc["waveform"], dtype=np.float32),
                "sample_rate": 24,
            },
            "_smooth_segment_entry_level": lambda _prev, wave, _sr: wave + 10,
            "_declick_segment": lambda _prev, wave, _sr, _ms: wave + 20,
            "_fit_audio_segment_to_cumulative": (
                lambda wave, target, written: wave[..., : max(0, target - written)]
            ),
            "_write_audio_raw": lambda f, wave: f.write(wave.astype(np.float32).tobytes()),
            "_audio_seam_tail": lambda wave, _sr: wave[..., -1:],
        }
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "pcm", "exec"), ns)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            final_pcm = root / "final.f32le"
            clips = [root / "clip1.f32le", root / "clip2.f32le"]
            segments = [
                {"frames": 2, "trim_frames": 0, "waveform": [[[1, 2], [3, 4]]]},
                {"frames": 2, "trim_frames": 0, "waveform": [[[5, 6], [7, 8]]]},
            ]
            errors = []
            sr, channels, written = ns["_write_preview_pcm_audio"](
                "ffmpeg", root / "cache", segments, 2, 24.0,
                final_pcm, "test", clips, errors,
            )
            self.assertEqual((sr, channels, written), (24, 2, 4))
            self.assertEqual(errors, [])
            self.assertEqual(final_pcm.read_bytes(), clips[0].read_bytes() + clips[1].read_bytes())

    def test_individual_mux_helper_never_rebuilds_audio_or_accepts_vae(self):
        fn = _function("motion_context_disk.py", "_export_individual_final_clips_from_pcm")
        arg_names = [arg.arg for arg in fn.args.args] + [arg.arg for arg in fn.args.kwonlyargs]
        self.assertIn("segment_paths", arg_names)
        self.assertIn("individual_audio_paths", arg_names)
        self.assertNotIn("vae", arg_names)
        self.assertIn("save_wav", arg_names)
        text = ast.unparse(fn)
        self.assertIn("_mux_final", text)
        self.assertIn("_raw_f32le_to_wav", text)
        self.assertNotIn("_load_cached_decoded_audio", text)
        self.assertNotIn("_fit_audio_segment_to_cumulative", text)
        self.assertNotIn("_smooth_segment_entry_level", text)
        self.assertNotIn("_declick_segment", text)

    def test_shared_final_path_assembles_audio_once_then_muxes_clips(self):
        fn = _function("motion_context_disk.py", "_export_final_from_exact_segment_caches")
        text = ast.unparse(fn)
        self.assertEqual(text.count("_write_preview_pcm_audio("), 1)
        self.assertIn("individual_raw_audio_paths=", text)
        final_mux = text.index("_mux_final(")
        individual_mux = text.index("_export_individual_final_clips_from_pcm", final_mux)
        self.assertLess(final_mux, individual_mux)
        self.assertIn("assembled video preserved", text)

    def test_individual_mux_writes_one_file_per_final_sidecar(self):
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        wanted = {"_next_individual_clips_dir", "_export_individual_final_clips_from_pcm"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sidecars = []
            audio = []
            for i in range(2):
                video = root / f"sidecar_{i}.mp4"
                video.write_bytes(f"video-{i}".encode())
                sidecars.append(video)
                pcm = root / f"audio_{i}.f32le"
                pcm.write_bytes(f"audio-{i}".encode())
                audio.append(pcm)

            mux_calls = []

            def mux(_ffmpeg, video, raw_audio, output, sr, channels, codec, bitrate, _log):
                mux_calls.append((Path(video), Path(raw_audio), Path(output), sr, channels, codec, bitrate))
                Path(output).write_bytes(Path(video).read_bytes() + b"+" + Path(raw_audio).read_bytes())

            ns = {
                "Path": Path,
                "uuid": uuid,
                "os": os,
                "shutil": shutil,
                "normalize_full_batch_export_profile": lambda x: dict(x),
                "_full_batch_export_profile_extension": lambda _x: "mp4",
                "_mux_final": mux,
                "_embed_final_metadata_in_place": lambda *a, **k: a[0],
            }
            exec(compile(ast.Module(body=nodes, type_ignores=[]), "helpers", "exec"), ns)
            final = root / "sequence.mp4"
            final.write_bytes(b"final")
            clips_dir, outputs, wavs = ns["_export_individual_final_clips_from_pcm"](
                "ffmpeg", sidecars, audio, final,
                {"codec": "H.264"}, "192k", 32000, 2, "test",
            )
            self.assertEqual(clips_dir, root / "sequence_clips")
            self.assertEqual(
                [p.name for p in outputs],
                ["sequence_clip_001.mp4", "sequence_clip_002.mp4"],
            )
            self.assertEqual(wavs, [])
            self.assertEqual([c[0] for c in mux_calls], sidecars)
            self.assertEqual([c[1] for c in mux_calls], audio)
            self.assertTrue(all(p.exists() for p in outputs))
            self.assertEqual(list(root.glob(".sequence_clips.*.tmp")), [])


    def test_editor_export_writes_separate_lossless_wav_beside_each_clip(self):
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        wanted = {"_next_individual_clips_dir", "_export_individual_final_clips_from_pcm"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "sidecar.mp4"; video.write_bytes(b"video")
            pcm = root / "audio.f32le"; pcm.write_bytes(b"pcm")
            ns = {
                "Path": Path, "uuid": uuid, "os": os, "shutil": shutil,
                "normalize_full_batch_export_profile": lambda x: dict(x),
                "_full_batch_export_profile_extension": lambda _x: "mp4",
                "_mux_final": lambda _f, v, a, out, *_args: Path(out).write_bytes(Path(v).read_bytes()),
                "_embed_final_metadata_in_place": lambda *a, **k: a[0],
                "_raw_f32le_to_wav": lambda _f, raw, out, *_args: Path(out).write_bytes(b"wav+" + Path(raw).read_bytes()),
            }
            exec(compile(ast.Module(body=nodes, type_ignores=[]), "helpers", "exec"), ns)
            final = root / "sequence.mp4"; final.write_bytes(b"final")
            clips_dir, outputs, wavs = ns["_export_individual_final_clips_from_pcm"](
                "ffmpeg", [video], [pcm], final, {"codec": "H.264"}, "192k", 32000, 2, "test", save_wav=True,
            )
            self.assertEqual([p.name for p in outputs], ["sequence_clip_001.mp4"])
            self.assertEqual([p.name for p in wavs], ["sequence_clip_001.wav"])
            self.assertEqual(wavs[0].read_bytes(), b"wav+pcm")

    def test_fl2va_exports_visible_timeline_sidecars(self):
        fn = _function("fl2va_engine.py", "export_fl2va_final")
        text = ast.unparse(fn)
        self.assertIn("segments=timeline_segments", text)
        self.assertIn("segment_paths=exact_segment_paths", text)

    def test_project_save_load_tracks_option_and_old_projects_default_off(self):
        source = (ROOT / "web" / "extender.js").read_text(encoding="utf-8")
        self.assertIn('"save_individual_clips",', source)
        self.assertIn('hasOwnProperty.call(finalSettings, "save_individual_clips")', source)
        self.assertIn('setWidgetValue(finalNode, "save_individual_clips", false)', source)

    def test_editor_bridge_is_enabled_for_clip_by_clip_and_full_batch(self):
        export_fn = _function("motion_context_disk.py", "export")
        text = ast.unparse(export_fn)
        self.assertIn("editor_batch_requested = bool(editor_connected and isinstance(cache, dict))", text)
        self.assertGreaterEqual(text.count("_export_video_editor_batch_from_cached_segments"), 1)
        self.assertIn("editor_batch if bool(editor_batch_requested) else None", text)

        fl2 = _function("fl2va_engine.py", "export_fl2va_final")
        fl2_text = ast.unparse(fl2)
        self.assertIn("_export_video_editor_batch_from_cached_segments", fl2_text)
        self.assertIn("sync_mode='incremental'", fl2_text)
        self.assertIn("editor_batch if bool(editor_batch_requested) else None", fl2_text)

    def test_editor_sync_payload_has_stable_source_clip_and_render_identity(self):
        payload_fn = _function("motion_context_disk.py", "_video_editor_batch_payload")
        text = ast.unparse(payload_fn)
        for field in ("source_id", "project_order", "render_id", "sync_mode", "clip_id"):
            self.assertIn(field, text)
        render_fn = _function("motion_context_disk.py", "_video_editor_render_id")
        render_text = ast.unparse(render_fn)
        self.assertIn("decoded_audio", render_text)
        self.assertIn("segment_path", render_text)

    def test_clip_by_clip_editor_export_uses_cached_sidecars_and_pcm_not_sampling(self):
        fn = _function("motion_context_disk.py", "_export_video_editor_batch_from_cached_segments")
        text = ast.unparse(fn)
        self.assertIn("_write_preview_pcm_audio", text)
        self.assertIn("_export_individual_final_clips_from_pcm", text)
        self.assertNotIn("_sample_h3", text)
        self.assertNotIn("vae.decode", text)



if __name__ == "__main__":
    unittest.main()
