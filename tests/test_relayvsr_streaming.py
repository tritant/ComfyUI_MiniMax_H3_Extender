"""CPU-only verification of RelayVSR's bounded streaming and safe fallbacks."""
import ast
import importlib.util
import json
import logging
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
try:
    import torch
except ImportError:  # CI without ComfyUI/PyTorch can still check metadata helpers
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def load_relay():
    pkg = types.ModuleType('stream_relay_pkg')
    pkg.__path__ = [str(ROOT)]
    sys.modules[pkg.__name__] = pkg
    spec = importlib.util.spec_from_file_location('stream_relay_pkg.relayvsr_final', ROOT / 'relayvsr_final.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class MockFlashVAE:
    def decode(self, latent, *, vae_options):
        images = vae_options['lq_images']
        return images.repeat_interleave(2, 1).repeat_interleave(2, 2)


class RelayStreaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg = shutil.which('ffmpeg')
        cls.ffprobe = shutil.which('ffprobe')

    def setUp(self):
        self.relay = load_relay()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _video(self, frames=49):
        if not self.ffmpeg:
            self.skipTest('ffmpeg not installed')
        output = self.root / 'original.mp4'
        subprocess.run([self.ffmpeg, '-y', '-v', 'error', '-f', 'lavfi',
                        '-i', 'testsrc2=size=96x64:rate=24', '-frames:v', str(frames),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(output)], check=True)
        return output

    @unittest.skipIf(torch is None, "PyTorch required for decoder smoke test")
    def test_streaming_chunks_match_full_reference_including_boundaries(self):
        r = self.relay
        fake = MockFlashVAE()
        for frames in (1, 2, 16, 31, 49, 61):
            pixels = np.arange(frames * 6 * 8 * 3, dtype=np.uint32).reshape(frames, 6, 8, 3).astype(np.uint8)
            # Last short segment is deliberately non-multiple of 15.
            keyframes = list(range(0, frames, 15))
            if keyframes[-1] != frames - 1:
                keyframes.append(frames - 1)
            sampled = torch.zeros(1, 48, len(keyframes), 1, 1)
            chunks = list(r._iter_relay_decoded_chunks(fake, sampled, pixels, keyframes, 0.5))
            result = torch.cat(chunks, dim=0)
            reference = (torch.from_numpy(pixels.copy()).float().div(255.0)
                         .repeat_interleave(2, 1).repeat_interleave(2, 2))
            if frames == 1:
                import torch.nn.functional as F
                source = torch.from_numpy(pixels.copy()).float().div(255.0)
                reference = F.interpolate(source.permute(0, 3, 1, 2), scale_factor=2,
                                          mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
            self.assertEqual(len(result), frames)
            torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_disk_frames_use_actual_count_and_clear_scratch(self):
        source = self._video(frames=49)
        r = self.relay
        with r._video_frames_memmap(self.ffmpeg, source, 96, 64, scratch_dir=str(self.root)) as (pixels, count):
            self.assertEqual(count, 49)
            self.assertIsInstance(pixels, np.memmap)
            self.assertEqual(pixels.shape, (49, 64, 96, 3))
            self.assertEqual(len(list(self.root.glob('h3_relay_frames_*.rgb'))), 1)
        self.assertEqual(len(list(self.root.glob('h3_relay_frames_*.rgb'))), 0)

    @unittest.skipIf(torch is None, "PyTorch required for decoder smoke test")
    def test_encoder_streams_49_frames_without_buffering_final_video(self):
        if not self.ffprobe:
            self.skipTest('ffprobe unavailable')
        source = self._video(frames=49)
        r = self.relay
        mod = types.ModuleType('stream_relay_pkg.motion_context_disk')
        mod._preferred_h264_ffmpeg = lambda path: path
        mod._h264_encode_args = lambda path, crf, preset: ['-c:v', 'libx264', '-crf', str(crf), '-preset', preset]
        sys.modules[mod.__name__] = mod
        target = self.root / 'upscale.mp4'
        with r._video_frames_memmap(self.ffmpeg, source, 96, 64, scratch_dir=str(self.root)) as (pixels, count):
            keyframes = [0, 15, 30, 45, 48]
            sampled = torch.zeros(1, 48, len(keyframes), 1, 1)
            r._encode_relay_chunks(self.ffmpeg, source, target, 96, 64, 24,
                                   MockFlashVAE(), sampled, pixels, keyframes, 0.5)
        self.assertTrue(target.exists())
        probe = subprocess.run([self.ffprobe, '-v', 'error', '-select_streams', 'v:0',
                                '-count_frames', '-show_entries', 'stream=nb_read_frames,width,height',
                                '-of', 'json', str(target)], check=True, capture_output=True, text=True)
        info = json.loads(probe.stdout)['streams'][0]
        self.assertEqual((int(info['width']), int(info['height'])), (192, 128))
        self.assertEqual(int(info['nb_read_frames']), 49)

    @unittest.skipIf(torch is None, "PyTorch required for decoder smoke test")
    def test_ffv1_flac_source_encodes_compatible_aac_mp4(self):
        if not self.ffprobe:
            self.skipTest('ffprobe unavailable')
        source = self.root / 'original.mkv'
        subprocess.run([
            self.ffmpeg, '-y', '-v', 'error', '-f', 'lavfi',
            '-i', 'testsrc2=size=96x64:rate=24', '-f', 'lavfi',
            '-i', 'sine=frequency=440:sample_rate=44100',
            '-frames:v', '17', '-map', '0:v', '-map', '1:a',
            '-c:v', 'ffv1', '-c:a', 'flac', '-shortest', str(source),
        ], check=True)
        r = self.relay
        info = r._ffprobe_media(self.ffmpeg, source)
        self.assertEqual(info[:2], (96, 64))
        self.assertEqual(r._relay_audio_encode_args(self.ffmpeg, source)[:2], ['-c:a', 'aac'])
        mod = types.ModuleType('stream_relay_pkg.motion_context_disk')
        mod._preferred_h264_ffmpeg = lambda path: path
        mod._h264_encode_args = lambda path, crf, preset: ['-c:v', 'libx264', '-crf', str(crf), '-preset', preset]
        sys.modules[mod.__name__] = mod
        output = self.root / 'relay.mp4'
        with r._video_frames_memmap(self.ffmpeg, source, 96, 64, scratch_dir=str(self.root)) as (pixels, count):
            keyframes = list(range(0, count, 15))
            if keyframes[-1] != count - 1:
                keyframes.append(count - 1)
            sampled = torch.zeros(1, 48, len(keyframes), 1, 1)
            r._encode_relay_chunks(self.ffmpeg, source, output, 96, 64, 24,
                                   MockFlashVAE(), sampled, pixels, keyframes, 0.5)
        probe = subprocess.run([self.ffprobe, '-v', 'error', '-select_streams', 'a:0',
                                '-show_entries', 'stream=codec_name', '-of', 'json', str(output)],
                               capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(probe.stdout)['streams'][0]['codec_name'], 'aac')

    def test_streamhash_ignores_metadata_but_detects_audio_change(self):
        source = self._video(frames=17)
        r = self.relay
        changed = self.root / 'changed.mp4'
        subprocess.run([self.ffmpeg, '-y', '-v', 'error', '-i', str(source),
                        '-map', '0', '-c', 'copy', '-metadata', 'title=Different metadata',
                        str(changed)], check=True)
        self.assertNotEqual(source.read_bytes(), changed.read_bytes())
        self.assertEqual(r._source_digest(source, self.ffmpeg),
                         r._source_digest(changed, self.ffmpeg))
        outputs = []
        for hz in (440, 880):
            outfile = self.root / f'audio_{hz}.mp4'
            subprocess.run([self.ffmpeg, '-y', '-v', 'error', '-i', str(source),
                            '-f', 'lavfi', '-i', f'sine=frequency={hz}:sample_rate=44100',
                            '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac',
                            '-shortest', str(outfile)], check=True)
            outputs.append(outfile)
        self.assertNotEqual(r._source_digest(outputs[0], self.ffmpeg),
                            r._source_digest(outputs[1], self.ffmpeg))

    def test_model_download_prefers_registered_canonical_folder(self):
        r = self.relay
        model_dir = self.root / 'models'
        (model_dir / 'unet').mkdir(parents=True)
        (model_dir / 'diffusion_models').mkdir(parents=True)
        folder_paths = types.ModuleType('folder_paths')
        folder_paths.get_folder_paths = lambda kind: [str(model_dir / 'unet'), str(model_dir / kind)]
        folder_paths.get_filename_list = lambda kind: []
        hub = types.ModuleType('huggingface_hub')
        calls = []
        def fake_download(repo_id, filename, local_dir):
            calls.append((repo_id, filename, Path(local_dir)))
            result = Path(local_dir) / filename
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_bytes(b'mock weights')
            return str(result)
        hub.hf_hub_download = fake_download
        with mock.patch.dict(sys.modules, {'folder_paths': folder_paths, 'huggingface_hub': hub}):
            result = r._find_or_download('diffusion_models')
        self.assertEqual(result, model_dir / 'diffusion_models' / r._FILES['diffusion_models'])
        self.assertEqual(len(calls), 1)
        self.assertFalse((model_dir / 'unet' / result.name).exists())

    def test_sidecar_write_is_atomic_and_cleans_staging(self):
        path = self.root / 'relay.json'
        path.write_text('old')
        self.relay._write_relay_sidecar_atomic(path, {'format': 1, 'detail': 0.5})
        self.assertEqual(json.loads(path.read_text())['detail'], 0.5)
        self.assertEqual(len(list(self.root.glob('.relay.json.*.tmp'))), 0)

    def test_clip_by_clip_handles_and_missing_total_are_safe(self):
        e = (ROOT / 'extender.py').read_text()
        indep = (ROOT / 'ref2va_independent.py').read_text()
        d = (ROOT / 'motion_context_disk.py').read_text()
        self.assertIn('previous_handle["project_total_clips"] = int(len(clips))', e)
        self.assertIn('previous_handle["project_total_clips"] = int(len(clips))', indep)
        self.assertIn('(project_total_clips > 0 and len(segments) >= project_total_clips)', d)

    def test_interrupt_still_saves_original_project_and_reraises(self):
        tree = ast.parse((ROOT / 'motion_context_disk.py').read_text())
        f = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == '_finish_final_decode_and_autosave')
        class InterruptProcessingException(BaseException):
            pass
        calls = []
        ns = {
            '_finish_with_optional_relay': lambda *a, **k: (_ for _ in ()).throw(InterruptProcessingException()),
            '_maybe_auto_save_project': lambda cache, path, fid, setting, clips, frames:
                (calls.append((path, setting)), {'project_autosave_path': 'saved.ext'})[1],
            '_LOG': logging.getLogger('relay-interrupt-tests'),
        }
        exec(compile(ast.Module(body=[f], type_ignores=[]), 'code', 'exec'), ns)
        original = self.root / 'h3.mp4'
        original.write_bytes(b'existing output')
        result = {'ui': {'h3_preview_info': [{}]}, 'result': ('original H3 VIDEO', None)}
        with self.assertRaises(InterruptProcessingException):
            ns['_finish_final_decode_and_autosave'](
                result, cache={'run_mode': 'full_batch'}, original_path=original,
                data_path=self.root / 'h3cache', unique_id='5', fps=24,
                workflow=None, prompt=None, relay_enabled=True, relay_requested=True,
                autosave_settings={'auto_save_project': True, 'relayvsr_x2': True},
                clip_count=2, frame_count=200,
            )
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][1]['relayvsr_cache_allowed'])
        self.assertEqual(result['result'][0], 'original H3 VIDEO')
        self.assertEqual(original.read_bytes(), b'existing output')


if __name__ == '__main__':
    unittest.main()
