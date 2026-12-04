"""Exercise the real final-output commit with a mocked inference and real disk files."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import shutil
from test_relayvsr_final import load_relay

ROOT = Path(__file__).resolve().parents[1]

class FaceFinalAtomic(unittest.TestCase):
    def run_commit(self, fail=None):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); out=root/'output'; out.mkdir(); cache=root/'cache'; cache.mkdir()
            source=out/'video_20261203_110000.mp4'; source.write_bytes(b'original')
            old=out/'video_20261203_105900.mp4'; old.write_bytes(b'older')
            data=cache/'chain.h3cache'; data.write_bytes(b'latents')
            data.with_suffix('.json').write_text(json.dumps({'segments':[{'frames':24}], 'fps':24}))
            neutral=cache/'chain.preview.mp4'; neutral.write_bytes(b'neutral')
            pkg=types.ModuleType('face_atomic'); pkg.__path__=[]
            spec=importlib.util.spec_from_file_location('face_atomic.face_refine_final',ROOT/'face_refine_final.py')
            adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
            disk=types.ModuleType('face_atomic.motion_context_disk')
            def embed(path,**kwargs):
                self.assertEqual(source.read_bytes(),b'original')
                if fail=='metadata': raise OSError('metadata failed')
            disk._embed_final_metadata_in_place=embed
            def preview(uid,path,*,copy_only=False):
                self.assertTrue(copy_only)
                self.assertEqual(source.read_bytes(),b'corrected')
                if fail=='preview': raise OSError('preview failed')
                dst=root/'preview.mp4'; shutil.copy2(path,dst); return dst
            disk._relay_preview_temp_path=preview
            disk._preview_temp_root=lambda:root
            disk._comfy_media_item=lambda p,*a:{'filename':p.name}
            disk._video_output_from_path=lambda p:Path(p)
            def write_meta(p,meta):
                if fail=='cache': raise OSError('cache failed')
                Path(p).write_text(json.dumps(meta))
            disk._write_json_atomic=write_meta
            engine=types.ModuleType('face_atomic.face_refine'); engine.__path__=[]
            io=types.ModuleType('face_atomic.face_refine.video_io');io.run_ffmpeg=lambda *a,**k:None
            comfy=types.ModuleType('comfy');comfy.__path__=[]
            mm=types.ModuleType('comfy.model_management')
            def interrupt():
                if fail=='interrupt': raise RuntimeError('interrupted')
            mm.throw_exception_if_processing_interrupted=interrupt
            def fake_refine(src,*a,destination,**kw):
                self.assertEqual(src,source)
                destination.write_bytes(b'corrected')
                if fail=='engine': raise OSError('inference failed')
            adapter.refine_finished_video=fake_refine
            mods={pkg.__name__:pkg,spec.name:adapter,disk.__name__:disk,engine.__name__:engine,io.__name__:io,
                  'face_atomic.relayvsr_final':load_relay(),'comfy':comfy,mm.__name__:mm}
            real_replace=__import__('os').replace
            def replace(src,dst):
                if fail=='locked_cache' and Path(dst)==data.with_suffix('.face_final.mp4'):
                    raise PermissionError('locked cache')
                if fail=='commit' and Path(dst)==source:
                    raise PermissionError('locked output')
                return real_replace(src,dst)
            with patch.dict(sys.modules,mods), patch('os.replace',side_effect=replace):
                args=(source,data,'42',24,object(),object(),object(),'{}',None,None)
                if fail in ('engine','metadata','interrupt','commit'):
                    with self.assertRaises((OSError,RuntimeError)):adapter.replace_final_with_faces(*args)
                    self.assertEqual(source.read_bytes(),b'original')
                    self.assertIsNone(adapter.current_face_cache(data))
                else:
                    final,item=adapter.replace_final_with_faces(*args)
                    self.assertEqual(final,source)
                    self.assertEqual(source.read_bytes(),b'corrected')
                    if fail=='preview':
                        self.assertTrue(item['filename'].startswith('h3_motion_preview_face_fallback_'))
                    else:
                        self.assertEqual(item['filename'],'preview.mp4')
                    face=adapter.current_face_cache(data)
                    if fail=='cache':
                        self.assertIsNone(face)
                    else:
                        self.assertIsNotNone(face)
                        self.assertEqual(face[0].read_bytes(),source.read_bytes())
                        self.assertNotEqual(face[0].stat().st_ino,source.stat().st_ino)
                        self.assertNotEqual((root/item['filename']).stat().st_ino,face[0].stat().st_ino)
                        if fail=='locked_cache':
                            self.assertIn('preview_file',face[1])
                self.assertEqual(old.read_bytes(),b'older')
                self.assertEqual(neutral.read_bytes(),b'neutral')
                self.assertEqual(data.read_bytes(),b'latents')
                self.assertEqual(sorted(p.name for p in out.iterdir()),sorted([source.name,old.name]))
    def test_success(self):self.run_commit()
    def test_failures_preserve_original(self):
        for stage in ['engine','metadata','interrupt','commit']:
            with self.subTest(stage=stage):self.run_commit(stage)

    def test_preview_and_cache_failure_never_roll_back(self):
        for stage in ['preview','cache','locked_cache']:
            with self.subTest(stage=stage):self.run_commit(stage)

    def test_only_marked_abandoned_staging_is_removed(self):
        import os
        import subprocess
        spec=importlib.util.spec_from_file_location('adapter_cleanup',ROOT/'face_refine_final.py')
        adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            active=root/'.h3_face_active';active.mkdir();adapter._mark_staging(active)
            unknown=root/'.h3_face_unknown';unknown.mkdir()
            dead=root/'.h3_face_dead';dead.mkdir()
            child=subprocess.Popen([sys.executable,'-c','pass']);child.wait()
            (dead/'.facerefine-owner.json').write_text(json.dumps({'format':1,'pid':child.pid,'created':0}))
            adapter._cleanup_stale_staging(root)
            self.assertTrue(active.exists())
            self.assertTrue(unknown.exists())
            self.assertFalse(dead.exists())
