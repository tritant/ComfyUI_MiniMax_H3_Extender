"""Regression tests for the final four RelayVSR release-audit fixes."""
import ast
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from test_relayvsr_streaming import load_relay

ROOT = Path(__file__).resolve().parents[1]


class FinalFourFixTests(unittest.TestCase):
    def setUp(self):
        self.relay = load_relay()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ffmpeg = shutil.which('ffmpeg')

    def test_disk_join_preserves_total_on_active_and_stopped_handles(self):
        tree = ast.parse((ROOT / 'motion_context_disk.py').read_text())
        maker = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name == '_make_handle')
        ns = {'Path': Path, 'CACHE_VERSION': 1}
        exec(compile(ast.Module(body=[maker], type_ignores=[]), '<handle>', 'exec'), ns)
        start = {'project_total_clips': 5}
        h1 = ns['_make_handle'](self.root/'cache.h3cache', self.root/'cache.json',
                                {'segments': [{}]}, 'clip_by_clip', previous_cache=start)
        self.assertEqual(h1['project_total_clips'], 5)
        h2 = ns['_make_handle'](self.root/'cache.h3cache', self.root/'cache.json',
                                {'segments': [{}, {}]}, 'clip_by_clip', stop=True,
                                previous_cache=h1)
        self.assertEqual(h2['project_total_clips'], 5)
        standalone = ns['_make_handle'](self.root/'cache.h3cache', self.root/'cache.json',
                                        {'segments': [{}]}, 'clip_by_clip')
        self.assertNotIn('project_total_clips', standalone)
        join = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                    and n.name == 'MiniMaxH3MotionContextDiskJoin')
        fn = next(n for n in join.body if isinstance(n, ast.FunctionDef) and n.name == 'join')
        handle_calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Name) and n.func.id == '_make_handle']
        self.assertEqual(len(handle_calls), 2)
        for call in handle_calls:
            passed = next(x for x in call.keywords if x.arg == 'previous_cache')
            self.assertEqual(passed.value.id, 'previous_cache')

    def _source(self, suffix='.mp4', audio='aac'):
        if not self.ffmpeg:
            self.skipTest('ffmpeg unavailable')
        path = self.root / ('source' + suffix)
        codec_video = 'ffv1' if suffix == '.mkv' else 'mpeg4'
        subprocess.run([
            self.ffmpeg, '-y', '-v', 'error', '-f', 'lavfi',
            '-i', 'testsrc2=size=96x64:rate=24:duration=1', '-f', 'lavfi',
            '-i', 'sine=frequency=440:sample_rate=44100:duration=1',
            '-map', '0:v:0', '-map', '1:a:0', '-c:v', codec_video,
            '-c:a', audio, '-shortest', str(path),
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return path

    def _disable_ffprobe(self):
        # A copied imageio-ffmpeg binary has no sibling ffprobe; PATH lookup is
        # also unavailable in the user's Windows Portable case.
        portable = self.root / 'portable_bin'
        portable.mkdir(exist_ok=True)
        binary = portable / ('ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')
        shutil.copy2(self.ffmpeg, binary)
        original_which = shutil.which
        return str(binary), mock.patch.object(self.relay.shutil, 'which',
                    side_effect=lambda name: None if name == 'ffprobe' else original_which(name))

    def test_portable_without_ffprobe_copies_aac(self):
        source = self._source()
        binary, patched = self._disable_ffprobe()
        with patched:
            self.assertEqual(self.relay._relay_audio_encode_args(binary, source, '320k'),
                             ['-c:a', 'copy'])

    def test_aac_relay_cache_signature_does_not_depend_on_unused_bitrate(self):
        source = self._source()
        model = self.root / 'weights.safetensors'
        model.write_bytes(b'weights')
        first = self.relay._metadata_signature(source, {'vae': model},
                                               ffmpeg=self.ffmpeg, audio_bitrate='128k')
        second = self.relay._metadata_signature(source, {'vae': model},
                                                ffmpeg=self.ffmpeg, audio_bitrate='320k')
        self.assertEqual(first, second)  # AAC audio is passed through unchanged.

    def test_final_decode_passes_selected_audio_bitrate_all_four_paths(self):
        tree = ast.parse((ROOT / 'motion_context_disk.py').read_text())
        final_node = next(x for x in tree.body if isinstance(x, ast.ClassDef)
                          and x.name == 'MiniMaxH3MotionContextDiskFinalDecode')
        calls = [node for node in ast.walk(final_node) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id == '_finish_final_decode_and_autosave']
        self.assertEqual(len(calls), 4)
        for call in calls:
            chosen = next(x.value for x in call.keywords if x.arg == 'audio_bitrate')
            self.assertIsInstance(chosen, ast.Name)
            self.assertEqual(chosen.id, 'audio_bitrate')

    def test_portable_without_ffprobe_transcodes_flac_at_selected_bitrate(self):
        source = self._source('.mkv', 'flac')
        binary, patched = self._disable_ffprobe()
        with patched:
            self.assertEqual(self.relay._relay_audio_encode_args(binary, source, '256k'),
                             ['-c:a', 'aac', '-b:a', '256k'])
            model = self.root / 'weights.safetensors'
            model.write_bytes(b'x')
            s1 = self.relay._metadata_signature(source, {'vae': model}, ffmpeg=binary,
                                                audio_bitrate='192k')
            s2 = self.relay._metadata_signature(source, {'vae': model}, ffmpeg=binary,
                                                audio_bitrate='320k')
            self.assertNotEqual(s1['audio_encode_args'], s2['audio_encode_args'])
            self.assertEqual(s1['source_sha256'], s2['source_sha256'])

    def test_encoder_failure_includes_ffmpeg_diagnostics(self):
        source = self._source()
        pkg = types.ModuleType('stream_relay_pkg.motion_context_disk')
        pkg._preferred_h264_ffmpeg = lambda ffmpeg: ffmpeg
        pkg._h264_encode_args = lambda *args: ['-c:v', 'nonexistent_encoder']
        with mock.patch.dict(sys.modules, {pkg.__name__: pkg}):
            with self.assertRaises(self.relay.RelayEncodeError) as caught:
                with self.relay._relay_ffmpeg_encoder(
                    self.ffmpeg, source, self.root/'failed.mp4', 192, 128, 24,
                ) as proc:
                    # Must supply one frame to let ffmpeg initialize the encoder.
                    proc.stdin.write(bytes(192*128*3))
        self.assertIn('Unknown encoder', str(caught.exception))

    def test_vram_cleanup_does_not_mask_original_error(self):
        r = self.relay
        source = self.root / 'input.mp4'
        source.write_bytes(b'original')
        weights = self.root / 'model.safetensors'
        weights.write_bytes(b'weights')
        disk = types.ModuleType('stream_relay_pkg.motion_context_disk')
        disk._embed_final_metadata_in_place = lambda *args, **kwargs: None
        calls = []
        def cleanup():
            calls.append('cleanup')
            if len(calls) == 2:
                raise RuntimeError('cleanup failed')
        def fail_sampler(*args, **kwargs):
            raise ValueError('original Relay GPU OOM')
        with mock.patch.dict(sys.modules, {disk.__name__: disk}), \
             mock.patch.object(r, '_find_or_download', return_value=weights), \
             mock.patch.object(r, '_make_relay_video', side_effect=fail_sampler), \
             mock.patch.object(r, 'free_vram_for_relay', side_effect=cleanup), \
             self.assertLogs(r._LOG, level='WARNING') as logged:
            with self.assertRaisesRegex(ValueError, 'original Relay GPU OOM'):
                r.upscale_finished_video(source, self.root/'cache.h3cache', 'ffmpeg')
        self.assertEqual(len(calls), 2)
        self.assertIn('cleanup failed', '\n'.join(logged.output))


if __name__ == '__main__':
    unittest.main()
