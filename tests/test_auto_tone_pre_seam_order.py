"""Auto Tone BEFORE the Ref2VA seam match (exact-final sidecars only).

* The refactored seam correction is bit-identical to the legacy in-place one
  (the neutral preview is unchanged), for any chunk size and dtype.
* Grading both sides then seam-matching keeps the join; grading after the
  seam match (legacy order) breaks it.
* Pre-graded uint8 frames reach FFmpeg untouched; float grades are applied
  before the single quantization; the float grade matches FFmpeg curves.
No ComfyUI import is needed (functions are extracted from the module source).
"""
import ast
import importlib.util
import logging
import math
from pathlib import Path
import shutil
import subprocess
import types
import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("h3_auto_tone_pre_seam", ROOT / "auto_tone.py")
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)

LEGACY = (ROOT / "tests" / "legacy_seam_reference.py").read_text(encoding="utf-8")


def _load(names):
    ns = {"torch": torch, "math": math, "_LOG": logging.getLogger("test")}
    body = []
    ram = ast.parse((ROOT / "motion_context_ram.py").read_text(encoding="utf-8"))
    body += [n for n in ram.body if isinstance(n, ast.FunctionDef) and n.name in ("_luma_map", "_luma_stats")]
    disk = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
    body += [n for n in disk.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), "isolated", "exec"), ns)
    exec(LEGACY, ns)
    return ns


def _pan(n, gain0, gain1, offset):
    yy, xx = np.mgrid[0:40, 0:64].astype(np.float32)
    frames = []
    for k in range(n):
        base = .2 + .55 * (0.5 + 0.5 * np.sin((xx + offset + 2 * k) / 9.0)) * (yy / 40 * .5 + .5)
        g = gain0 + (gain1 - gain0) * k / max(1, n - 1)
        rgb = np.stack([base * .95, base, base * 1.05], -1) * g
        frames.append(rgb)
    return torch.from_numpy(np.clip(np.stack(frames), 0, 1)).float()


@unittest.skipIf(torch is None, "torch unavailable")
class PreSeamAutoToneTests(unittest.TestCase):
    def setUp(self):
        self.ns = _load({"_correct_current_segment", "_seam_correction_params",
                         "_seam_global_stage", "_apply_seam_correction", "_write_image_frames"})

    def test_refactored_seam_is_bit_identical_to_legacy(self):
        torch.manual_seed(1)
        for trial in range(27):
            dtype = (torch.float32, torch.bfloat16, torch.float16)[trial % 3]
            n = (1, 2, 3, 4, 5, 7, 9, 17, 30)[trial % 9]
            prev = (torch.rand(6, 12, 16, 3) * .5 + torch.rand(1) * .4).to(dtype)
            cur = (torch.rand(n, 12, 16, 3) * .6 + torch.rand(1) * .4).clamp(0, 1).to(dtype)
            a, b = cur.clone(), cur.clone()
            self.ns["_legacy_correct_current_segment"](prev, a)
            self.ns["_correct_current_segment"](prev, b, chunk_frames=(1, 3, 8)[trial % 3])
            self.assertTrue(torch.equal(a, b), f"trial {trial}")

    def test_grade_before_seam_keeps_the_join(self):
        luma = self.ns["_luma_map"]
        prev = _pan(24, .80, .92, 0)
        cur = _pan(24, 1.05, 1.15, 48)
        a = auto.analyze_decoded_clip(prev, 24, 100)
        b = auto.analyze_decoded_clip(cur, 24, 100)
        exported_prev = auto.grade_frames(prev, a)
        legacy = cur.clone()
        self.ns["_correct_current_segment"](prev, legacy)
        legacy = auto.grade_frames(legacy, b)
        new = auto.grade_frames(cur, b)
        params = self.ns["_seam_correction_params"](auto.grade_frames(prev[-4:], a), new[:7])
        self.ns["_apply_seam_correction"](new, 0, params)
        jump = lambda x: abs(float(luma(exported_prev[-1]).mean() - luma(x[0]).mean()))
        self.assertLess(jump(new), 3 / 255)
        self.assertLess(jump(new), jump(legacy))

    def test_previous_clip_reference_uses_its_exported_grade(self):
        frames = torch.full((2, 4, 4, 3), .4)
        manual = {"color_adjustment": {"contrast": 120., "brightness": 100., "saturation": 100.}}
        self.assertGreater(float(auto.apply_exported_grade(frames, manual).mean()), .38)
        self.assertLess(float(auto.apply_exported_grade(frames, manual).mean()), .4)
        auto_desc = {"final_video_auto_tone": True, "color_adjustment": {},
                     "final_video_auto_adjustment": {"auto_curve": [[0, 0], [.4, .5], [1, 1]],
                                                     "saturation": 100.}}
        self.assertAlmostEqual(float(auto.apply_exported_grade(frames, auto_desc).mean()), .5, places=2)
        self.assertTrue(torch.allclose(auto.apply_exported_grade(frames, {}), frames))
        self.assertNotEqual(auto.exported_grade_signature(manual), auto.exported_grade_signature(auto_desc))

    def test_writer_passes_pregraded_uint8_and_applies_float_transform(self):
        class Pipe:
            def __init__(self): self.data = bytearray()
            def write(self, b): self.data += bytes(b)
        proc = types.SimpleNamespace(stdin=Pipe())
        u8 = torch.randint(0, 256, (3, 2, 2, 3), dtype=torch.uint8)
        self.ns["_write_image_frames"](proc, u8)
        self.assertEqual(bytes(proc.stdin.data), u8.numpy().tobytes())
        proc = types.SimpleNamespace(stdin=Pipe())
        self.ns["_write_image_frames"](proc, torch.full((2, 2, 2, 3), .2),
                                       transform=lambda x: x * 2)
        self.assertEqual(set(proc.stdin.data), {102})

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_float_grade_matches_ffmpeg_curves(self):
        adj = {"auto_curve": [[0., 0.], [.1, .03], [.35, .3], [.6, .68], [.9, .97], [1., 1.]],
               "auto_rgb_curves": [[[0, 0], [.5, .52], [1, 1]], [[0, 0], [.5, .47], [1, 1]],
                                   [[0, 0], [.5, .51], [1, 1]]],
               "saturation": 92.}
        ramp = np.linspace(0, 1, 256, dtype=np.float32)
        img = np.stack(np.meshgrid(ramp, ramp[::-1])[:1] * 3, -1)[:16]
        img[..., 1] = img[..., 0][:, ::-1]
        u8 = np.rint(img * 255).astype(np.uint8)
        out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-s", "256x16", "-i", "pipe:0", "-vf",
                              auto.ffmpeg_auto_tone_filter(adj), "-f", "rawvideo", "-pix_fmt",
                              "rgb24", "pipe:1"], input=u8.tobytes(), capture_output=True)
        self.assertEqual(out.returncode, 0, out.stderr.decode(errors="replace"))
        ff = np.frombuffer(out.stdout, np.uint8).reshape(u8.shape).astype(np.float32)
        ours = auto.grade_frames(torch.from_numpy(u8.astype(np.float32) / 255.), adj).numpy() * 255
        self.assertLessEqual(float(np.abs(ff - ours).max()), 3.0)

    def test_pipeline_wiring_order(self):
        text = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        render = text[text.index("def _render_one_final_video_segment("):]
        render = render[:render.index("\ndef ")]
        self.assertLess(render.index("_pregrade_current_segment(previous_raw, current_raw"),
                        render.index("_correct_current_segment(previous_raw, current_raw)"))
        self.assertIn("seam_ref=seam_ref", text)
        self.assertEqual(text.count("auto_grade=auto_grade,"), 1)
        self.assertEqual(text.count("auto_grade=candidate_grade"), 2)
        self.assertIn("transform=frame_transform", text)
        self.assertNotIn("video_filter = ffmpeg_auto_tone_filter", text)

    def test_interrupt_during_pregrade_publishes_nothing(self):
        import sys
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_pregrade_current_segment")

        class StripRelative(ast.NodeTransformer):
            def visit_ImportFrom(self, n):
                return None if n.level else n
        node = ast.fix_missing_locations(StripRelative().visit(node))
        ns = dict(self.ns, analyze_decoded_clip=auto.analyze_decoded_clip,
                  apply_exported_grade=auto.apply_exported_grade, grade_frames=auto.grade_frames,
                  exported_grade_signature=auto.exported_grade_signature,
                  ramp_source=auto.ramp_source)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "isolated", "exec"), ns)

        class Interrupted(Exception):
            pass
        calls = {"n": 0}

        def check():
            calls["n"] += 1
            if calls["n"] == 2:
                raise Interrupted()
        comfy = types.ModuleType("comfy")
        mm = types.ModuleType("comfy.model_management")
        mm.throw_exception_if_processing_interrupted = check
        mm.get_torch_device = lambda: torch.device("cpu")
        comfy.model_management = mm
        saved = {k: sys.modules.get(k) for k in ("comfy", "comfy.model_management")}
        sys.modules.update({"comfy": comfy, "comfy.model_management": mm})
        try:
            prev, cur = _pan(8, .8, .9, 0), _pan(20, 1.05, 1.1, 16)
            untouched = cur.clone()
            grade = {"fps": 24., "strength": 100.}
            with self.assertRaises(Interrupted):
                ns["_pregrade_current_segment"](prev, cur, {}, grade)
            self.assertNotIn("video_u8", grade)          # nothing half-built kept
            self.assertTrue(torch.equal(cur, untouched))  # raw pair not modified
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_previous_reference_is_the_baked_grade(self):
        desc = {"final_video_auto_tone": True,
                "final_video_auto_adjustment": {"auto_curve": [[0, 0], [.5, .6], [1, 1]]},
                "color_adjustment": {"contrast": 130., "brightness": 100., "saturation": 100.}}
        self.assertEqual(auto.exported_grade_of(desc)[0], "auto")

    def test_pregraded_buffer_released_on_exceptions(self):
        text = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        for fn, var in (("def cache_full_batch_ref2va_segment(", "auto_grade"),
                        ("def _export_live_candidate_preview(", "candidate_grade")):
            body = text[text.index(fn):]
            body = body[:body.index("\ndef ")]
            final = body[body.rindex("    finally:"):]
            self.assertIn(f'{var}.pop("video_u8", None)', final)
        ensure = text[text.index("def _ensure_ref2va_final_segment_cache("):]
        ensure = ensure[:ensure.index("\ndef ")]
        self.assertIn('pregraded.pop("video_u8", None)', ensure[ensure.rindex("    finally:"):])
        unlock = text[text.index("def _unlock_invalidated_final_grade("):]
        self.assertIn('"final_video_seam_ref"', unlock[:unlock.index("\ndef ")])

    def test_every_exact_preview_also_offers_the_uncorrected_one(self):
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        fl2va = (ROOT / "fl2va_engine.py").read_text(encoding="utf-8")
        self.assertEqual(disk.count('"neutral_video": _comfy_media_item(preview_path, fps, "temp") if exact_preview_enabled else None'), 2)
        self.assertEqual(fl2va.count('"neutral_video": d._comfy_media_item(preview_path, fps, "temp") if exact_preview_enabled else None'), 2)
        self.assertIn('"neutral_video": neutral_item if exact_restored is not None else None', disk)
        self.assertEqual(disk.count("_publish_exact_final_preview(") - 1, 2)   # def + 2 calls
        self.assertEqual(fl2va.count("_publish_exact_final_preview("), 2)

    def test_continuous_shot_grade_ramp(self):
        frames = _pan(12, .9, 1.0, 0)
        own = {"auto_curve": [[0, 0], [.3, .2], [.7, .85], [1, 1]], "auto_curve_mode": "luma",
               "saturation": 100.}
        prev = {"final_video_auto_tone": True,
                "final_video_auto_adjustment": {"auto_curve": [[0, 0], [.5, .6], [1, 1]],
                                                "auto_ramp_from": {"kind": None, "adjustment": None}}}
        adj = dict(own, auto_ramp_from=auto.ramp_source(prev))
        self.assertNotIn("auto_ramp_from", adj["auto_ramp_from"]["adjustment"])  # end grade only
        out = auto.grade_frames(frames, adj, first_index=0, total=12)
        self.assertTrue(torch.allclose(out[0], auto.apply_exported_grade(frames[:1], prev)[0], atol=1e-5))
        self.assertTrue(torch.allclose(out[-1], auto.grade_frames(frames[-1:], own)[0], atol=1e-5))
        # chunked (encoder cursor) == whole clip
        parts = [auto.grade_frames(frames[i:i + 5], adj, first_index=i, total=12) for i in range(0, 12, 5)]
        self.assertTrue(torch.allclose(torch.cat(parts), out, atol=1e-6))
        # without position the clip's own (end) grade is used
        self.assertTrue(torch.allclose(auto.grade_frames(frames, adj), auto.grade_frames(frames, own)))

    def test_ramp_wiring(self):
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        fl2va = (ROOT / "fl2va_engine.py").read_text(encoding="utf-8")
        pre = disk[disk.index("def _pregrade_current_segment("):]
        pre = pre[:pre.index("\ndef ")]
        self.assertIn('adjustment["auto_ramp_from"] = ramp_source(previous_desc)', pre)
        self.assertIn("first_index=start, total=n", pre)
        self.assertIn('first_index=_cursor["i"], total=_total', disk)
        self.assertIn('str(desc.get("first_source") or "manual") == "previous_clip"', fl2va)


if __name__ == "__main__":
    unittest.main()
