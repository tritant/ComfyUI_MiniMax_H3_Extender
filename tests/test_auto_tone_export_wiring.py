"""Static safeguards: Auto Tone is final-export only, manual keeps priority."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class AutoToneIntegration(unittest.TestCase):
    def test_node_option_is_optional_and_off_by_default(self):
        tree = ast.parse((ROOT / 'motion_context_disk.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MiniMaxH3MotionContextDiskFinalDecode')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'INPUT_TYPES')
        fn.decorator_list = []
        ns = {'CACHE_TYPE': 'CACHE'}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'schema', 'exec'), ns)
        fields = ns['INPUT_TYPES'](cls)
        self.assertNotIn('auto_tone_final', fields['required'])
        self.assertFalse(fields['optional']['auto_tone_final'][1]['default'])
        self.assertEqual(fields['optional']['auto_tone_strength'][1]['default'], 100.0)
        self.assertEqual(list(fields['required'])[-1], 'save_individual_clips')

    def test_full_batch_uses_first_segment_encode_without_transcode(self):
        source = (ROOT / 'motion_context_disk.py').read_text()
        a = source.index('final_video_mode, individual_export_info = _export_final_from_exact_segment_caches(')
        b = source.index('        _embed_final_metadata_in_place(output_path', a)
        self.assertNotIn('_apply_auto_tone_to_finished_file(', source[a:b])
        self.assertIn('auto_tone=bool(auto_tone_final)', source)
        self.assertIn('analyze_decoded_clip(video, float(fps), strength=auto_tone_strength)', source)
        self.assertIn('encoded_adjustment', source)
        self.assertIn('auto_tone=use_auto, auto_adjustment=auto_adjustment', source)

    def test_fl2va_and_independent_first_encode(self):
        source = (ROOT / 'fl2va_engine.py').read_text()
        self.assertIn('auto_tone_final=False,', source)
        a = source.index('final_video_mode, individual_export_info = d._export_final_from_exact_segment_caches(')
        b = source.index('    d._embed_final_metadata_in_place(output_path', a)
        self.assertNotIn('d._apply_auto_tone_to_finished_file(', source[a:b])
        self.assertIn('final_auto_tone=bool(auto_tone_final)', source)
        self.assertIn('analyze_decoded_clip(', source)
        self.assertIn('result = export_fl2va_final(**kwargs)', (ROOT / 'ref2va_independent.py').read_text())

    def test_no_changes_in_motion_context(self):
        extender = (ROOT / 'extender.py').read_text()
        # Extender now reads the downstream Auto Tone switch only to bake a
        # freshly sampled Full-Batch clip at its first video encode. No sampler
        # or Motion Context conditioning is affected.
        self.assertIn('def _final_decode_auto_tone_from_prompt(', extender)
        self.assertIn('allow_initial_grade=True', extender)
        self.assertNotIn('motion_color_drift', extender)
        self.assertNotIn('motion_color_drift', (ROOT / 'motion_context_ram.py').read_text())

    def test_auto_uses_manual_ffmpeg_filter_and_separate_metadata(self):
        disk = (ROOT / 'motion_context_disk.py').read_text()
        self.assertIn('video_filter = _ffmpeg_color_filter(', disk)
        self.assertIn('"final_video_auto_adjustment"', disk)
        self.assertIn('"final_video_auto_adjustment"', (ROOT / 'fl2va_engine.py').read_text())
        # The corrected final is built from uncompressed VAE images, then muxed
        # from original encoded segment packets, not via a second FFmpeg filter.
        self.assertIn('_replace_output_from_exact_final_segments(', disk)
        self.assertIn('auto_tone=bool(auto_tone_final)', disk)
        fl2va = (ROOT / 'fl2va_engine.py').read_text()
        self.assertIn('d._replace_output_from_exact_final_segments(', fl2va)
        self.assertIn('final_auto_tone=bool(auto_tone_final)', fl2va)

    def test_clip_by_clip_never_transcodes_corrected_preview(self):
        disk = (ROOT / 'motion_context_disk.py').read_text()
        start = disk.index('        if effective_mode == "clip_by_clip":', disk.index('class MiniMaxH3MotionContextDiskFinalDecode'))
        end = disk.index('        # Full Batch is strictly incremental', start)
        branch = disk[start:end]
        self.assertIn('_replace_output_from_exact_final_segments(', branch)
        self.assertIn('auto_tone=bool(auto_tone_final)', branch)
        self.assertNotIn(' _auto_tone_timeline(', branch)
        self.assertNotIn('_apply_color_timeline_to_file(', branch)
        self.assertIn('color_timeline=None', branch)

        fl2va = (ROOT / 'fl2va_engine.py').read_text()
        start = fl2va.index('    if effective_mode == "clip_by_clip":', fl2va.index('def export_fl2va_final('))
        end = fl2va.index('    # Full Batch: every plan owns', start)
        branch = fl2va[start:end]
        self.assertIn('d._replace_output_from_exact_final_segments(', branch)
        self.assertNotIn('d._auto_tone_timeline(', branch)
        self.assertNotIn('d._apply_color_timeline_to_file(', branch)

    def test_new_clip_candidate_encodes_auto_from_decoded_rgb(self):
        disk = (ROOT / 'motion_context_disk.py').read_text()
        start = disk.index('def _export_live_candidate_preview(')
        end = disk.index('def _restore_cached_preview_without_decode(', start)
        self.assertIn('decoded_video=current_video', disk[start:end])
        self.assertIn('auto_tone=bool(auto_tone)', disk[start:end])
        self.assertIn('auto_tone=bool(auto_tone_final)', disk)

if __name__ == '__main__':
    unittest.main()
