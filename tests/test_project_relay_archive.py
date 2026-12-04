import ast
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]


def load_functions(filename, names, ns):
    tree = ast.parse((ROOT / filename).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), ns)


class ProjectRelayArchiveTests(unittest.TestCase):
    def test_archive_code_mentions_relay_members(self):
        text = (ROOT / 'extender.py').read_text()
        self.assertIn('cache/relayvsr_x2.mp4', text)
        self.assertIn('cache/relayvsr_x2.json', text)
        self.assertIn('"relayvsr_x2": {', text)
        self.assertIn('def _project_relay_cache_paths', text)

    def test_replace_cache_transaction_replaces_and_clears_relay_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner = 'node42'
            def cache_owner(owner_id, mode, motion):
                return f'{owner_id}_{mode}_{int(bool(motion))}'
            def chain_paths(cache_owner_id):
                base = root / cache_owner_id / 'chain.h3cache'
                base.parent.mkdir(parents=True, exist_ok=True)
                return base, base.with_suffix('.json')
            ns = {
                'Path': Path,
                'os': os,
                'shutil': shutil,
                'uuid': uuid,
                '_normalize_generation_mode': lambda mode: mode,
                '_project_cache_owner_id': cache_owner,
                '_chain_paths': chain_paths,
                '_decoded_preview_cache_path': lambda data: Path(str(data) + '.preview.bin'),
                '_decoded_preview_video_cache_path': lambda data: Path(str(data) + '.preview_video.bin'),
                '_decoded_audio_cache_path': lambda data: Path(str(data) + '.audio.bin'),
            }
            load_functions('extender.py', {'_project_relay_cache_paths', '_replace_cache_transaction'}, ns)
            replace_cache = ns['_replace_cache_transaction']
            relay_paths = ns['_project_relay_cache_paths']

            target_data, target_manifest = chain_paths(cache_owner(owner, 'ref2va', True))
            target_data.write_bytes(b'old latent')
            target_manifest.write_text('{}', encoding='utf-8')
            old_video, old_meta = relay_paths(target_data)
            old_video.write_bytes(b'old relay video')
            old_meta.write_text('{"format": 1}', encoding='utf-8')
            face_video=target_data.with_suffix('.face_final.mp4')
            face_meta=target_data.with_suffix('.face_final.json')
            face_video.write_bytes(b'old faces');face_meta.write_text('{}')

            incoming = root / 'incoming'
            incoming.mkdir()
            new_data = incoming / 'chain.h3cache'
            new_manifest = incoming / 'chain.json'
            new_relay_video = incoming / 'relayvsr_x2.mp4'
            new_relay_meta = incoming / 'relayvsr_x2.json'
            new_data.write_bytes(b'new latent')
            new_manifest.write_text('{"segments": []}', encoding='utf-8')
            new_relay_video.write_bytes(b'new relay video')
            new_relay_meta.write_text('{"format": 1}', encoding='utf-8')
            new_face_video=incoming/'face_final.mp4';new_face_video.write_bytes(b'new faces')
            new_face_meta=incoming/'face_final.json';new_face_meta.write_text('{"format":1}')

            replace_cache(
                owner,
                new_data=new_data,
                new_manifest=new_manifest,
                new_relay_video=new_relay_video,
                new_relay_sidecar=new_relay_meta,
                new_face_video=new_face_video, new_face_sidecar=new_face_meta,
                generation_mode='ref2va',
                motion_context=True,
            )
            self.assertEqual(target_data.read_bytes(), b'new latent')
            self.assertEqual(target_manifest.read_text(encoding='utf-8'), '{"segments": []}')
            self.assertEqual(old_video.read_bytes(), b'new relay video')
            self.assertEqual(old_meta.read_text(encoding='utf-8'), '{"format": 1}')
            self.assertEqual(face_video.read_bytes(),b'new faces')
            self.assertEqual(face_meta.read_text(),'{"format":1}')

            replace_cache(owner, generation_mode='ref2va', motion_context=True)
            self.assertFalse(target_data.exists())
            self.assertFalse(target_manifest.exists())
            self.assertFalse(old_video.exists())
            self.assertFalse(old_meta.exists())
            self.assertFalse(face_video.exists())
            self.assertFalse(face_meta.exists())

    def test_full_batch_export_autosaves_after_relay(self):
        text = (ROOT / 'motion_context_disk.py').read_text()
        self.assertLess(text.index('result = _finish_with_optional_relay('), text.index('info.update(_maybe_auto_save_project('))
        self.assertIn('def _finish_final_decode_and_autosave', text)
        self.assertIn('original_path, unique_id, effective_settings', text)


if __name__ == '__main__':
    unittest.main()
