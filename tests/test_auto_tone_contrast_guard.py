"""Regression (v5): Auto Tone must not blow highlights or steepen harsh clips.

Uses real H.264 encode/decode and the original problematic P5/P50/P95 setup.
No ComfyUI import is needed; previously validated/COMPUTED cache tests stay intact.
"""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('h3_auto_tone_contrast_guard', ROOT / 'auto_tone.py')
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)


def _test_frame():
    frame = np.empty((108, 192, 3), dtype=np.uint8)
    # Reproduces the reported high-dynamic-range distribution reasonably:
    # 5% near black, median very dark, P95 close to 0.826.
    frame[:13] = 1
    frame[13:65] = 24
    frame[65:87] = 64
    frame[87:] = 211
    return frame


def _hazy_frame():
    yy, xx = np.mgrid[0:108, 0:192]
    y = .30 + .40 * (xx / 192 * .6 + yy / 108 * .4)
    return np.clip(np.rint(np.stack([y] * 3, -1) * 255), 0, 255).astype(np.uint8)


def _curve(adj):
    pts = np.array(adj['auto_curve'], dtype=float)
    return lambda x: float(np.interp(x, pts[:, 0], pts[:, 1]))


class AutoToneContrastGuardTests(unittest.TestCase):
    def test_reported_dark_clip_curves_are_safe(self):
        ms = [auto._frame_metrics(_test_frame())] * 8
        self.assertEqual(auto._auto_adjustment_from_frames(ms, 0), auto._NEUTRAL)
        for strength in (25, 100, 200):
            adj = auto._auto_adjustment_from_frames(ms, strength)
            points = adj['auto_curve']
            self.assertEqual(points[0], [0., 0.])
            self.assertEqual(points[-1][0], 1.)
            self.assertTrue(all(b[0] - a[0] >= .008 - 1e-5 for a, b in zip(points, points[1:])))
            self.assertTrue(all(b[1] >= a[1] for a, b in zip(points, points[1:])))

    def test_large_highlight_area_is_not_blown_to_white(self):
        # 13 % of the frame sits at P95 = .826: it may brighten, never clip.
        ms = [auto._frame_metrics(_test_frame())] * 8
        for strength in (100, 200):
            f = _curve(auto._auto_adjustment_from_frames(ms, strength))
            self.assertLess(f(211 / 255), .985)
            self.assertGreaterEqual(f(24 / 255), 24 / 255)   # dark midtones not crushed

    def test_harsh_crushed_and_blown_clip_is_not_steepened(self):
        frame = np.empty((108, 192, 3), dtype=np.uint8)
        frame[:30] = 0
        frame[30:54] = 70
        frame[54:78] = 180
        frame[78:] = 255
        ms = [auto._frame_metrics(frame)] * 8
        for strength in (100, 200):
            tone, _ = auto._tone_model(auto._clip_statistics(auto._frame_histograms(ms, {})), strength)
            self.assertLess(tone.s_amount, 0.)          # relief, never an S-boost
            self.assertGreaterEqual(tone(.08), .08)     # crushed shadows opened
            f = _curve(auto._auto_adjustment_from_frames(ms, strength))
            self.assertLessEqual(f(.92), .95)           # no extra push into white

    def test_per_clip_analysis_changes_with_clip_content(self):
        a = auto._auto_adjustment_from_frames([auto._frame_metrics(_hazy_frame())] * 6, 100)
        b = auto._auto_adjustment_from_frames([auto._frame_metrics(_test_frame())] * 6, 100)
        self.assertNotEqual(a['auto_curve'], b['auto_curve'])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg unavailable')
    def test_real_h264_encode_hazy_contrast_increases_with_strength(self):
        rgb = _hazy_frame()
        measurements = [auto._frame_metrics(rgb)] * 19
        spreads = []
        with tempfile.TemporaryDirectory() as td:
            for strength in (0, 100, 200):
                adj = auto._auto_adjustment_from_frames(measurements, strength)
                vf = auto.ffmpeg_auto_tone_filter(adj) or 'null'
                out = Path(td) / f'segment_{strength}.mp4'
                encode = subprocess.run([
                    'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', '192x108',
                    '-r', '24', '-i', 'pipe:0', '-vf', vf, '-c:v', 'libx264',
                    '-crf', '10', '-pix_fmt', 'yuv420p', str(out),
                ], input=rgb.tobytes(), capture_output=True, timeout=15)
                self.assertEqual(encode.returncode, 0, encode.stderr.decode('utf8', 'replace'))
                decode = subprocess.run([
                    'ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(out),
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
                ], capture_output=True, timeout=15)
                self.assertEqual(decode.returncode, 0, decode.stderr.decode('utf8', 'replace'))
                result = np.frombuffer(decode.stdout, np.uint8).reshape(rgb.shape)
                spreads.append(np.percentile(result[:, :, 1], 95) - np.percentile(result[:, :, 1], 5))
        self.assertGreater(spreads[1], spreads[0])
        self.assertGreater(spreads[2], spreads[1])


if __name__ == '__main__':
    unittest.main()
