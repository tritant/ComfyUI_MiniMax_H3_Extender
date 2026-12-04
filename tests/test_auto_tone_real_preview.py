"""The Auto Tone player must show the exact finalized MP4, not a CSS approximation."""
import ast
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _extract_preview_helpers():
    tree = ast.parse((ROOT / 'motion_context_disk.py').read_text(encoding='utf-8'))
    names = {
        '_exact_preview_temp_path', '_latest_exact_preview_temp_path',
        '_exact_preview_metadata_path', '_exact_preview_signature',
        '_publish_exact_final_preview', '_restored_exact_final_preview',
    }
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'Path': Path, 'json': json, 'os': os, 'shutil': shutil,
          'PREVIEW_ROTATION_SLOTS': 3}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'preview_helpers', 'exec'), ns)
    return ns


class ExactPreviewTests(unittest.TestCase):
    def test_published_mp4_is_bit_exact_and_restore_respects_strength(self):
        ns = _extract_preview_helpers()
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            ns['_preview_temp_root'] = lambda: tmp
            ns['_safe_name'] = str
            ns['_source_meta'] = lambda manifest: None
            ns['_write_json_atomic'] = lambda path, data: Path(path).write_text(json.dumps(data), encoding='utf-8')
            src = tmp / 'actual_video.mp4'
            content = b'original H.264 encoded packets / no reencode' * 23
            src.write_bytes(content)
            desc = {'clip_id':'c1','frames':243,'final_video_auto_tone':True,
                    'final_video_auto_strength':200.0,'final_video_auto_adjustment':{'contrast':82}}
            manifest = {'sequence_mode':'ref2va','segments':[desc]}
            preview = ns['_publish_exact_final_preview'](
                src, 'node2', manifest=manifest, segments=[desc], strength=200., cache_owner='cache1')
            self.assertEqual(preview.read_bytes(), content)
            self.assertIsNotNone(ns['_restored_exact_final_preview'](
                'node2', manifest=manifest, segments=[desc], strength=200., cache_owner='cache1'))
            self.assertIsNone(ns['_restored_exact_final_preview'](
                'node2', manifest=manifest, segments=[desc], strength=0., cache_owner='cache1'))
            edited = dict(desc, color_adjustment={'contrast':92.})
            self.assertIsNone(ns['_restored_exact_final_preview'](
                'node2', manifest=manifest, segments=[edited], strength=200., cache_owner='cache1'))

    def test_exact_preview_does_not_overwrite_neutral_manual_preview(self):
        disk = (ROOT / 'motion_context_disk.py').read_text(encoding='utf-8')
        js = (ROOT / 'web/live_preview.js').read_text(encoding='utf-8')
        fl2va = (ROOT / 'fl2va_engine.py').read_text(encoding='utf-8')
        self.assertIn('h3_final_preview_', disk)
        self.assertIn('h3_motion_preview_', disk)
        self.assertIn('if filename.startswith("h3_final_preview_"):', disk)
        self.assertIn('color_timeline = None', disk)
        self.assertIn('state.colorPreviewBaked ? "none"', js)
        self.assertIn('state.colorPreviewBaked = Boolean(meta?.color_preview_baked)', js)
        self.assertIn('_publish_exact_final_preview(', fl2va)
        self.assertIn('"color_preview_baked": exact_preview_enabled', disk)
        self.assertIn('"color_preview_baked": exact_preview_enabled', fl2va)
        self.assertNotIn('_apply_auto_tone_to_finished_file(', disk[disk.index('class MiniMaxH3MotionContextDiskFinalDecode'):])


if __name__ == '__main__':
    unittest.main()
