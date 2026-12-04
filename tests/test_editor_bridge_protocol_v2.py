"""Check the actual Extender bridge protocol without importing GPU/ComfyUI."""
import ast
import json
from pathlib import Path
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = (
    '_video_editor_legacy_source_id', '_video_editor_cache_variants',
    '_video_editor_source_id', '_video_editor_source_aliases',
    '_video_editor_next_revision', '_video_editor_project_order',
    '_video_editor_render_id', '_video_editor_batch_id', '_video_editor_batch_payload',
)


def engine():
    tree = ast.parse((ROOT / 'motion_context_disk.py').read_text(encoding='utf8'))
    declarations = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    ns = {'Path': Path, 'json': json, 'threading': threading, '_EDITOR_SYNC_REVISION_LOCK': threading.Lock(),
          '_EDITOR_SYNC_LAST_REVISION': 0,
          'normalize_full_batch_export_profile': lambda x: dict(x)}
    exec(compile(ast.Module(body=declarations, type_ignores=[]), 'h3_bridge_protocol', 'exec'), ns)
    return ns


class ExtenderEditorProtocol(unittest.TestCase):
    def test_one_source_across_motion_and_fl2va_modes_and_old_aliases(self):
        ns = engine()
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / ('chain_extender_42' + suffix + '.h3cache')
                     for suffix in ('', '_fl2va', '_ref2va_independent')]
            actual = [ns['_video_editor_source_id'](p) for p in paths]
            self.assertEqual(len(set(actual)), 1)
            self.assertTrue(all(len(ns['_video_editor_source_aliases'](p)) == 2 for p in paths))
            all_legacy = [ns['_video_editor_legacy_source_id'](p) for p in paths]
            self.assertEqual(len(set(all_legacy)), 3)
            for p in paths:
                self.assertEqual(set(ns['_video_editor_source_aliases'](p)), set(all_legacy) - {actual[0]})
            other = Path(td) / 'chain_extender_99.h3cache'
            self.assertNotEqual(actual[0], ns['_video_editor_source_id'](other))

    def test_v2_snapshot_contains_stable_clips_full_order_and_revision(self):
        ns = engine()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'chain_extender_42_fl2va.h3cache'
            source.write_bytes(b'data')
            segment = root / 'sidecar.mp4'; segment.write_bytes(b'video')
            video = root / 'export.mp4'; video.write_bytes(b'export')
            audio = root / 'export.wav'; audio.write_bytes(b'audio')
            kwargs = dict(data_path=source, manifest={'editor_clip_order': ['A','B','C']},
                          segment_paths=[segment], segments=[{'clip_id':'A','frames':121, 'trim_frames':0}],
                          clip_paths=[video], wav_paths=[audio], fps=24.0,
                          export_profile={'codec':'H.264'},sync_mode='incremental')
            first = ns['_video_editor_batch_payload'](**kwargs)
            second = ns['_video_editor_batch_payload'](**kwargs)
            self.assertEqual(first['version'], 2)
            self.assertEqual(first['project_order'], ['A','B','C'])
            self.assertEqual(first['clips'][0]['clip_id'], 'A')
            self.assertEqual(first['clips'][0]['duration'], 121 / 24.0)
            self.assertTrue(first['state_complete'])
            self.assertEqual(first['batch_id'], second['batch_id'])
            self.assertGreater(int(second['snapshot_revision']), int(first['snapshot_revision']))
            self.assertEqual(first['source_id'], second['source_id'])
            self.assertEqual(len(first['source_aliases']), 2)


if __name__ == '__main__':
    unittest.main()
