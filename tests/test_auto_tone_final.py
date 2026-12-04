"""Independent final-video Auto Tone smoke tests; no ComfyUI dependency."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("h3_auto_tone", ROOT / "auto_tone.py")
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)


class AutoToneTests(unittest.TestCase):
    def test_detects_overcontrast_not_a_foreign_reference(self):
        # Identical dark/light halves make a deliberately very wide histogram.
        histogram = np.zeros(256, dtype=np.int64)
        histogram[5] = 10000
        histogram[250] = 10000
        setting = auto._auto_adjustment(histogram, 3500, 20000, 5)
        self.assertLess(setting["contrast"], 100)
        self.assertGreaterEqual(setting["contrast"], 82)

    def test_moderate_histogram_not_unnecessarily_corrected(self):
        histogram = np.zeros(256, dtype=np.int64)
        histogram[80] = 10000
        histogram[170] = 10000
        setting = auto._auto_adjustment(histogram, 4000, 20000, 6)
        self.assertGreaterEqual(setting["contrast"], 100)
        self.assertLessEqual(setting["contrast"], 105)
        self.assertEqual(setting["saturation"], 100)
        self.assertEqual(setting["brightness"], 100)

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_decoded_rgb_is_analyzed_without_compressed_intermediate(self):
        import torch
        video = torch.empty((72, 90, 160, 3), dtype=torch.float32)
        video[:, :, :80, :] = 5 / 255
        video[:, :, 80:, :] = 250 / 255
        result = auto.analyze_decoded_clip(video, fps=12)
        self.assertLessEqual(result["contrast"], 100.0)
        self.assertGreaterEqual(result["contrast"], 60.0)

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_decoded_flat_rgb_is_expanded(self):
        import torch
        video = torch.empty((72, 90, 160, 3), dtype=torch.float32)
        video[:, :, :80, :] = 80 / 255
        video[:, :, 80:, :] = 170 / 255
        result = auto.analyze_decoded_clip(video, fps=12)
        self.assertGreater(result["contrast"], 100)
        self.assertLessEqual(result["contrast"], 180)

    def test_manual_priority_in_finished_video(self):
        if subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode:
            self.skipTest("FFmpeg unavailable")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "assembled.mp4"
            w, h, fps = 160, 90, 12
            encoder = subprocess.Popen([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(path)
            ], stdin=subprocess.PIPE)
            for i in range(72):
                # First 3 seconds high contrast, next 3 seconds moderate.
                low, high = (8, 245) if i < 36 else (85, 170)
                frame = np.empty((h, w, 3), dtype=np.uint8)
                frame[:, :w//2, :] = low
                frame[:, w//2:, :] = high
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            self.assertEqual(encoder.wait(), 0)
            manual = {"contrast": 115.0, "saturation": 105.0, "brightness": 100.0}
            base = {"contrast": 100.0, "saturation": 100.0, "brightness": 100.0}
            timeline = [
                {"index": 0, "start": 0.0, "end": 3.0, "adjustment": base, "modified": False},
                {"index": 1, "start": 3.0, "end": 6.0, "adjustment": manual, "modified": True},
            ]
            results = auto.analyze_assembled_video("ffmpeg", path, timeline)
            self.assertTrue(results[0]["auto_tone"])
            self.assertIn("auto_curve", results[0]["adjustment"])
            self.assertGreaterEqual(results[0]["samples"], 2)
            self.assertEqual(results[1]["adjustment"], manual)
            self.assertTrue(results[1]["modified"])
            self.assertFalse(results[1]["auto_tone"])


if __name__ == "__main__":
    unittest.main()
