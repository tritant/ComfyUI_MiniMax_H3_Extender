"""Small CPU-only ZIP writer integration tests, with no ComfyUI dependency."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
import zipfile

from test_relayvsr_final import load_relay

ROOT = Path(__file__).resolve().parents[1]


class RelayPortableArchive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root
        self.data = root / 'chain.h3cache'
        self.data.write_bytes(b'HEADERlatentvideoaudio')
        self.manifest = {
            'fps': 24, 'sequence_mode': 'ref2va', 'geometry': {'video_w': 64, 'video_h': 42},
            'segments': [{'clip_id': 'a', 'index': 0, 'frames': 24, 'segment_end': self.data.stat().st_size}],
            'final_frame_count': 24,
        }
        self.manifest_path = self.data.with_suffix('.json')
        self.manifest_path.write_text(json.dumps(self.manifest), encoding='utf-8')
        self.original = root / 'source.mp4'
        self.original.write_bytes(b'original output with embedded metadata')
        self.relay_video = root / 'chain.relayvsr_x2.mp4'
        self.relay_video.write_bytes(b'finished RelayVSR x2 test video')
        self.relay_sidecar = root / 'chain.relayvsr_x2.json'
        r = load_relay()
        self.relay_module = r
        self.relay_sidecar.write_text(json.dumps({
            'format': 1, 'detail': 0.5,
            'source_sha256': r._source_digest(self.original),
            'h3_state': r._h3_cache_identity(self.data, self.manifest),
            'h3_original_output': str(self.original),
            'model_files': {},
        }), encoding='utf-8')
        pkg = types.ModuleType('relay_portable_test_pkg')
        pkg.__path__ = []
        sys.modules[pkg.__name__] = pkg
        sys.modules['relay_portable_test_pkg.relayvsr_final'] = r
        spec = importlib.util.spec_from_file_location(pkg.__name__+'.face_refine_final', ROOT/'face_refine_final.py')
        face = importlib.util.module_from_spec(spec); spec.loader.exec_module(face)
        sys.modules[spec.name] = face
        self.addCleanup(lambda: sys.modules.pop(spec.name, None))
        self.face = face
        self.addCleanup(lambda: sys.modules.pop('relay_portable_test_pkg.relayvsr_final', None))
        self.addCleanup(lambda: sys.modules.pop('relay_portable_test_pkg', None))
        
        def cache_snapshot(owner, payload):
            return {
                'data_path': self.data, 'manifest': copy.deepcopy(self.manifest),
                'data_limit': self.data.stat().st_size, 'audio_limit': 0,
                'preview_path': root / 'not_present.mp4', 'preview_is_full': False,
            }
        ns = {
            '__name__': 'relay_portable_test_pkg.extender',
            '__package__': 'relay_portable_test_pkg',
            'copy': copy, 'Path': Path, 'json': json, 'os': os, 'zipfile': zipfile,
            're': __import__('re'), 'PROJECT_FORMAT': 'test_ext', 'PROJECT_FORMAT_VERSION': 4,
            'BUILD': 'test', 'CACHE_VERSION': 12,
            '_generation_mode_from_project_payload': lambda _: 'ref2va',
            '_motion_context_from_project_payload': lambda _: True,
            '_project_cache_owner_id': lambda owner, mode, motion: owner,
            '_chain_paths': lambda owner: (self.data, self.manifest_path),
            '_load_manifest_from_paths': lambda data, meta: json.loads(Path(meta).read_text()),
            '_refs_from_project_payload': lambda _: [],
            '_write_refs_to_project_payload': lambda p, refs: refs,
            '_fl2va_frame_entries': lambda p: [],
            '_clips_from_project_payload': lambda _: [{'id': 'a', 'validated': True}],
            '_local_ref_assets_from_clips': lambda clips: ({}, {}),
            '_continue_video_from_project_payload': lambda _: None,
            '_project_cache_snapshot': cache_snapshot,
            '_restore_project_generation_seeds': lambda p, m: None,
            '_base_resolution_from_manifest': lambda m: None,
            '_project_filename': lambda name: str(name),
            '_project_now_iso': lambda: '2026-11-17T10:00:00Z',
            '_project_relay_cache_paths': lambda data: (
                Path(data).with_suffix('.relayvsr_x2.mp4'), Path(data).with_suffix('.relayvsr_x2.json')
            ),
            '_write_json_atomic': lambda path, obj: Path(path).write_text(json.dumps(obj)),
            '_zip_write_prefix': lambda z, name, path, limit: z.writestr(name, Path(path).read_bytes()[:limit]),
        }
        tree = ast.parse((ROOT / 'extender.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_build_project_archive')
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'extender.py', 'exec'), ns)
        self.save_archive = ns['_build_project_archive']

    def payload(self, enabled=True, detail=50, face=False):
        return {'extender': {'settings': {}, 'clips': [{'id': 'a', 'validated': True}]},
                'final_decode': {'settings': {'relayvsr_x2': enabled, 'relayvsr_detail': detail, 'face_refine_enabled': face}}}

    def save(self, **kwargs):
        dest = self.root / 'project.ext'
        metadata = self.save_archive('node42', 'project.ext', self.payload(**kwargs), dest)
        with zipfile.ZipFile(dest) as z:
            files = set(z.namelist())
            relay_present = 'cache/relayvsr_x2.mp4' in files
            if relay_present:
                self.assertEqual(z.read('cache/relayvsr_x2.mp4'), self.relay_video.read_bytes())
                self.assertIn('cache/relayvsr_x2.json', files)
            self.assertEqual(z.read('cache/chain.h3cache'), self.data.read_bytes())
            self.assertIn('cache/chain.json', files)
            self.assertEqual(bool(metadata['cache']['relayvsr_x2']['present']), relay_present)
            return relay_present

    def make_face(self):
        self.original.write_bytes(b'corrected finished movie')
        video, meta = self.face.face_cache_paths(self.data)
        video.write_bytes(self.original.read_bytes())
        face_meta = {'format': 1, 'source_sha256': self.relay_module._source_digest(self.original),
                     'h3_state': self.relay_module._h3_cache_identity(self.data, self.manifest),
                     'preview_bytes': video.stat().st_size}
        meta.write_text(json.dumps(face_meta))
        relay_meta = json.loads(self.relay_sidecar.read_text())
        relay_meta.update(source_sha256=face_meta['source_sha256'], face_source=True)
        self.relay_sidecar.write_text(json.dumps(relay_meta))
        return video, meta

    def test_archive_embeds_corrected_and_matching_relay(self):
        video, meta = self.make_face()
        self.assertTrue(self.save(face=True))
        with zipfile.ZipFile(self.root/'project.ext') as z:
            self.assertEqual(z.read('cache/face_final.mp4'), video.read_bytes())
            self.assertEqual(json.loads(z.read('cache/face_final.json')), json.loads(meta.read_text()))
            self.assertTrue(json.loads(z.read('project.json'))['cache']['face_refine_final'])
        self.assertFalse(self.save(face=False))
        with zipfile.ZipFile(self.root/'project.ext') as z:
            self.assertNotIn('cache/face_final.mp4', z.namelist())

    def test_archive_normalizes_locked_cache_fallback(self):
        video, meta = self.make_face()
        unique = video.with_name(video.stem + '.' + 'a'*32 + '.mp4')
        video.rename(unique)
        local = json.loads(meta.read_text())
        local['preview_file'] = unique.name
        meta.write_text(json.dumps(local))
        self.assertTrue(self.save(face=True))
        with zipfile.ZipFile(self.root/'project.ext') as z:
            self.assertEqual(z.read('cache/face_final.mp4'), unique.read_bytes())
            self.assertNotIn('preview_file', json.loads(z.read('cache/face_final.json')))
        self.assertEqual(self.face.current_face_cache(self.data)[0], unique)
        self.face.clear_face_cache(self.data)
        self.assertFalse(unique.exists())

    def test_archive_face_only_and_mismatching_relay(self):
        self.make_face()
        relay_meta = json.loads(self.relay_sidecar.read_text())
        relay_meta['source_sha256'] = '0'*64
        self.relay_sidecar.write_text(json.dumps(relay_meta))
        self.assertFalse(self.save(face=True))
        with zipfile.ZipFile(self.root/'project.ext') as z:
            self.assertEqual(z.read('cache/face_final.mp4'), self.original.read_bytes())
        self.assertFalse(self.save(face=True, enabled=False))

    def test_face_cache_rejects_changed_latents_and_portable_manifest(self):
        video, meta = self.make_face()
        self.assertIsNotNone(self.face.current_face_cache(self.data))
        self.data.write_bytes(b'another cache')
        self.assertIsNone(self.face.current_face_cache(self.data))
        self.assertIsNotNone(self.face.current_face_cache(self.data, portable=True))
        self.manifest['segments'][0]['frames'] += 17
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.assertIsNone(self.face.current_face_cache(self.data, portable=True))
        self.assertFalse(self.save(face=True))
        with zipfile.ZipFile(self.root/'project.ext') as z:
            self.assertNotIn('cache/face_final.mp4', z.namelist())

    def test_embeds_matching_upscale_with_h3_project(self):
        self.assertTrue(self.save(face=False))
        self.assertFalse(self.save(face=True))
        self.assertTrue(self.save(face=False))
        with zipfile.ZipFile(self.root/'project.ext') as z:
            self.assertNotIn('cache/face_final.mp4', z.namelist())
            self.assertIn('cache/relayvsr_x2.mp4', z.namelist())

    def test_skips_upscale_if_relay_is_disabled(self):
        self.assertFalse(self.save(enabled=False))

    def test_skips_upscale_if_detail_changed_without_decode(self):
        self.assertFalse(self.save(detail=90))

    def test_skips_upscale_if_original_h3_movie_has_been_replaced(self):
        self.original.write_bytes(b'completely different video')
        self.assertFalse(self.save())

    def test_skips_upscale_if_h3_cache_changed(self):
        self.manifest['segments'][0]['frames'] += 17
        self.manifest_path.write_text(json.dumps(self.manifest), encoding='utf-8')
        self.assertFalse(self.save())


if __name__ == '__main__':
    unittest.main()
