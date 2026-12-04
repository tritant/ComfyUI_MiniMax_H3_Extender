"""Ensure editor-only exports are disposable and user exports remain permanent."""
import ast
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]

def function(name):
    tree = ast.parse((ROOT/'motion_context_disk.py').read_text(encoding='utf-8'))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)

class EditorTemporaryExports(unittest.TestCase):
    def test_temp_bridge_outputs_are_marked_and_saved_clips_remain_permanent(self):
        nodes = [function('_next_individual_clips_dir'), function('_export_individual_final_clips_from_pcm')]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root/'cache'; cache.mkdir()
            video = root/'sidecar.mp4'; video.write_bytes(b'v')
            pcm = root/'clip.f32le'; pcm.write_bytes(b'a')
            final = root/'final.mp4'; final.write_bytes(b'f')
            ns = {'Path': Path, 'uuid': uuid, 'os': os, 'shutil': shutil,
                  '_ensure_cache_root': lambda: cache,
                  'normalize_full_batch_export_profile': lambda x: {'codec': 'H.264'},
                  '_full_batch_export_profile_extension': lambda x: 'mp4',
                  '_mux_final': lambda _f,v,a,o,*args: Path(o).write_bytes(Path(v).read_bytes()),
                  '_embed_final_metadata_in_place': lambda *args, **kw: None,
                  '_raw_f32le_to_wav': lambda _f,a,o,*args: Path(o).write_bytes(Path(a).read_bytes())}
            exec(compile(ast.Module(body=nodes, type_ignores=[]), 'mocked', 'exec'), ns)
            out = ns['_export_individual_final_clips_from_pcm']
            temp_dir, mp4, wav = out('ffmpeg',[video],[pcm],final,{},'192k',48000,2,'t',save_wav=True,editor_temporary=True)
            self.assertEqual(temp_dir.parent, cache/'_editor_sync_temp')
            self.assertEqual((temp_dir/'.h3_editor_sync.marker').read_text(), 'MiniMaxH3EditorSyncV1')
            self.assertTrue(mp4[0].is_file() and wav[0].is_file())
            permanent, mp4, wav = out('ffmpeg',[video],[pcm],final,{},'192k',48000,2,'t',save_wav=True)
            self.assertEqual(permanent, root/'final_clips')
            self.assertFalse((permanent/'.h3_editor_sync.marker').exists())
            self.assertTrue(mp4[0].is_file() and wav[0].is_file())

    def test_full_batch_editor_only_does_not_activate_save_individual(self):
        text = ast.unparse(function('_export_final_from_exact_segment_caches'))
        self.assertIn('editor_temporary=bool(editor_batch_requested and (not save_individual_clips))', text)
        fl = (ROOT/'fl2va_engine.py').read_text(encoding='utf-8')
        self.assertIn('save_individual_clips=bool(save_individual_clips),', fl)
        self.assertIn('editor_temp_dir', text)

if __name__ == '__main__':
    unittest.main()
