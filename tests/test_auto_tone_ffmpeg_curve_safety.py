"""Regression: extreme black/white percentiles must never break FFmpeg curves.

Uses the exact coordinates reported by the Windows Full Batch BrokenPipe incident.
All tests remain independent of ComfyUI's Python environment.
"""
from __future__ import annotations
import ast
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import types
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('h3_autotone_curve_safe', ROOT / 'auto_tone.py')
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)


class TestFFmpegCurveSafety(unittest.TestCase):
    @staticmethod
    def original_report():
        return {
            'contrast': 98.279, 'brightness': 120., 'saturation': 92.015,
            'auto_curve': [[0., 0.], [.00167, .095], [.09319, .15819],
                           [.82585, .905], [1., 1.]],
        }

    def test_reported_curve_is_sanitized_to_ffmpeg_spacing(self):
        original = self.original_report()
        raw_points = [p.copy() for p in original['auto_curve']]
        result = auto.ffmpeg_auto_tone_filter(original)
        self.assertIn('0.00800/0.09500', result)
        self.assertEqual(raw_points, original['auto_curve'])
        xs = [x for x, _ in auto._ffmpeg_safe_curve_points(raw_points)]
        self.assertTrue(all(b-a >= .00799 for a,b in zip(xs, xs[1:])))

    def test_clamps_shadow_and_highlight_knots_at_strength_200(self):
        # v5: extreme near-black / near-white distributions still produce
        # monotone, endpoint-anchored, FFmpeg-spaced master and RGB curves.
        frame = np.empty((108, 192, 3), dtype=np.uint8)
        frame[:13] = 0
        frame[13:65] = 24
        frame[65:87] = (70, 90, 60)
        frame[87:] = 255
        ms = [auto._frame_metrics(frame)] * 8
        for force in (100, 200):
            adj = auto._auto_adjustment_from_frames(ms, force)
            curves = [adj['auto_curve']] + list(adj.get('auto_rgb_curves', []))
            for points in curves:
                self.assertEqual(points[0][0], 0.)
                self.assertEqual(points[-1][0], 1.)
                self.assertGreaterEqual(points[1][0], .008)
                self.assertLessEqual(points[-2][0], .992)
                self.assertTrue(all(b[0]-a[0] >= .00799 for a,b in zip(points, points[1:])))
                self.assertTrue(all(b[1] >= a[1] for a,b in zip(points, points[1:])))

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg not installed')
    def test_actual_h264_encoder_with_user_reported_filter(self):
        # Run the SAME filtered first-encode route used by Motion Context Disk;
        # without the fix, FFmpeg exits before accepting input frames.
        ff_filter = auto.ffmpeg_auto_tone_filter(self.original_report())
        with tempfile.TemporaryDirectory() as td:
            target = Path(td)/'exact_report.mp4'
            w,h=160,90
            frame=np.empty((h,w,3),dtype=np.uint8)
            frame[:,:w//2]=3
            frame[:,w//2:]=249
            p = subprocess.Popen([
                'ffmpeg','-hide_banner','-loglevel','error','-y',
                '-f','rawvideo','-pix_fmt','rgb24','-s:v',f'{w}x{h}',
                '-r','24','-i','pipe:0','-vf',ff_filter,'-an',
                '-c:v','libx264','-pix_fmt','yuv420p',str(target),
            ],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            output,error = p.communicate(frame.tobytes()*4, timeout=12)
            self.assertEqual(p.returncode,0,error.decode(errors='replace'))
            self.assertGreater(target.stat().st_size,512)

    def test_broken_pipe_includes_original_ffmpeg_error(self):
        # Extract the tiny dependency-free implementation, because the module
        # imports ComfyUI and torch at the top level.
        tree=ast.parse((ROOT/'motion_context_disk.py').read_text(encoding='utf-8'))
        method=next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name=='_write_image_frames')
        ns={'Path':Path, 'torch':types.SimpleNamespace(uint8='uint8')}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'isolated','exec'),ns)
        class FakePart:
            def __init__(self,*a): pass
            def detach(self): return self
            def float(self): return self
            def clamp(self,*a): return self
            def mul(self,*a): return self
            def add_(self,*a): return self
            def to(self,*a): return self
            def cpu(self): return self
            def contiguous(self): return self
            def numpy(self): return np.zeros((1,3),dtype=np.uint8)
            def __getitem__(self,*a): return self
            @property
            def shape(self): return (8,2,2,3)
        class FakePipe:
            def write(self,*a): raise BrokenPipeError(32, 'Broken pipe')
        proc=types.SimpleNamespace(stdin=FakePipe(), wait=lambda timeout: 234)
        with tempfile.TemporaryDirectory() as td:
            log=Path(td)/'ffmpeg.log'
            log.write_text('Key point coordinates too close or not strictly increasing')
            with self.assertRaisesRegex(RuntimeError,'Key point coordinates too close'):
                ns['_write_image_frames'](proc,FakePart(),ffmpeg_log_path=log)

if __name__=='__main__': unittest.main()
