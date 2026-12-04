"""CPU-only integration tests; no H3 inference or GUI is mocked as validated."""
import ast
import functools
import inspect
import importlib.util
import json
import logging
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TREE = ast.parse((ROOT / 'motion_context_disk.py').read_text(encoding='utf-8'))
NODE = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'MiniMaxH3MotionContextDiskFinalDecode')
SPEC = importlib.util.spec_from_file_location('adapter', ROOT / 'face_refine_final.py')
ADAPTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ADAPTER)


def method(name, ns):
    n = next(n for n in NODE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    n = ast.parse(ast.unparse(n)).body[0]
    n.decorator_list = []
    exec(compile(ast.Module(body=[n], type_ignores=[]), '<face-schema>', 'exec'), ns)
    return ns[name]


class FaceRefineIntegration(unittest.TestCase):
    def test_append_only_schema_matches_standalone(self):
        required = method('INPUT_TYPES', {'CACHE_TYPE': 'CACHE'})(None)['required']
        self.assertEqual(list(required)[-4:], ['relayvsr_x2', 'relayvsr_detail', 'face_refine_enabled', 'face_refine_settings'])
        self.assertIs(required['face_refine_enabled'][1]['default'], False)
        self.assertEqual(json.loads(required['face_refine_settings'][1]['default']), ADAPTER.DEFAULTS)
        self.assertNotIn('atlas_size', ADAPTER.DEFAULTS)
        self.assertNotIn('faces_per_atlas', ADAPTER.DEFAULTS)
        self.assertEqual(ADAPTER.parse_settings('{"atlas_size":641,"faces_per_atlas":4}'), ADAPTER.DEFAULTS)
        self.assertEqual(ADAPTER.DEFAULTS['max_faces'], 10)
        self.assertEqual(ADAPTER.DEFAULTS['confidence'], .20)
        self.assertEqual(ADAPTER.DEFAULTS['crop_factor'], 2.2)
        self.assertEqual(ADAPTER.parse_settings('{"max_faces":5,"crop_factor":1.8}')['max_faces'], 5)
        self.assertEqual(ADAPTER.DEFAULTS['steps'], 2)
        self.assertEqual(ADAPTER.DEFAULTS['denoise'], .25)
        self.assertEqual(ADAPTER.parse_settings('{}'), ADAPTER.DEFAULTS)
        self.assertEqual(ADAPTER.parse_settings('{"max_face_height":250}')['max_face_height'], 250)
        for invalid in ('[]', '{"max_faces":0}', '{"denoise":NaN}', '{"detect_cuts":1}'):
            with self.assertRaises(ValueError):
                ADAPTER.parse_settings(invalid)

    def test_no_extra_sockets_or_sampler_override(self):
        schema = method('INPUT_TYPES', {'CACHE_TYPE':'CACHE'})(None)
        self.assertNotIn('optional', schema)
        self.assertEqual(list(schema['required'])[:3], ['cache','vae','audio_vae'])
        export = next(n for n in NODE.body if isinstance(n, ast.FunctionDef) and n.name=='export')
        self.assertFalse(any(arg.arg in ('face_refine_model','face_refine_clip','face_refine_sigmas') for arg in export.args.args))
        self.assertNotIn('sigmas', inspect.signature(ADAPTER.refine_finished_video).parameters)

    def test_runtime_cache_uses_active_model_without_serialization(self):
        tree = ast.parse((ROOT / 'extender.py').read_text(encoding='utf-8'))
        defs = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('_FaceRefineRuntimeCache','_carry_face_refine_runtime')]
        ns = dict(inspect=inspect,functools=functools,_normalize_generation_mode=lambda mode:mode)
        exec(compile(ast.Module(body=defs,type_ignores=[]),'<runtime>','exec'),ns)
        class Model: pass
        model,fl2va,clip,sigmas = Model(),Model(),Model(),object()
        base = {'data_path':'disk','project_snapshot':{'project':{'test':True}}}
        calls=[]
        @ns['_carry_face_refine_runtime']
        def execute(model,clip,generation_mode='ref2va',motion_context=True,run_mode='full_batch',**kwargs):
            calls.append(1)
            return {'ui':{'existing':[1]},'result':(base,1,2)}
        for mode,motion in [('ref2va',True),('ref2va',False),('fl2va',False)]:
            for run in ('full_batch','clip_by_clip'):
                result = execute(model,clip,generation_mode=mode,motion_context=motion,run_mode=run,fl2va_model=fl2va,sigmas=sigmas)
                handle=result['result'][0]
                self.assertIsInstance(handle,dict)
                self.assertEqual(handle,base)
                self.assertIsNot(handle,base)
                self.assertEqual(json.loads(json.dumps(handle)),base)
                self.assertEqual(handle.face_refine_runtime,(fl2va if mode=='fl2va' else model,clip))
                self.assertEqual(result['result'][1:],(1,2))
                self.assertEqual(result['ui'],{'existing':[1]})
        self.assertEqual(len(calls),6)
        self.assertFalse(hasattr(base,'face_refine_runtime'))
        self.assertEqual(execute(None,clip,generation_mode='fl2va')['result'][0].face_refine_runtime,(None,clip))
        import weakref, gc
        ephemeral=Model()
        ref=weakref.ref(ephemeral)
        handle=execute(ephemeral,clip)['result'][0]
        del ephemeral
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(handle.face_refine_runtime,(None,clip))
        # A non-weakrefable input must not silently fall back to a strong ref.
        self.assertEqual(execute(object(),clip)['result'][0].face_refine_runtime,(None,clip))
        # Disk Join preserves inherited weak references, never synthesizes a model.
        join=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='_make_handle')
        env={'Path':Path,'CACHE_VERSION':1}
        exec(compile(ast.Module(body=[join],type_ignores=[]),'<join>','exec'),env)
        inherited=env['_make_handle']('disk','meta',{'segments':[]},'full_batch',previous_cache=execute(model,clip)['result'][0])
        self.assertEqual(inherited.face_refine_runtime,(model,clip))
        self.assertIs(type(env['_make_handle']('disk','meta',{'segments':[]},'full_batch')),dict)
        # The runtime transport must be outside the snapshot decorator, which copies the dict.
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and any(isinstance(v,ast.FunctionDef) and v.name=='extend' for v in n.body))
        extend=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='extend')
        self.assertEqual([d.id for d in extend.decorator_list],['_carry_face_refine_runtime','_capture_full_batch_project'])

    def test_on_prompt_holds_runtime_until_final_decode_and_disk_join(self):
        import gc, weakref
        tree=ast.parse((ROOT/'extender.py').read_text(encoding='utf-8'))
        names={'_FaceRefineRuntimeCache','_carry_face_refine_runtime'}
        ns=dict(inspect=inspect,functools=functools,_normalize_generation_mode=lambda mode:mode,__package__='face_lease_test')
        exec(compile(ast.Module(body=[n for n in tree.body if getattr(n,'name',None) in names],type_ignores=[]),'<lease>','exec'),ns)
        spec=importlib.util.spec_from_file_location('face_lease_test.face_refine_delivery',ROOT/'face_refine_delivery.py')
        delivery=importlib.util.module_from_spec(spec);spec.loader.exec_module(delivery)
        package=types.ModuleType('face_lease_test');package.__path__=[]
        class Model:pass
        @ns['_carry_face_refine_runtime']
        def execute(model,clip,prompt=None,unique_id=None,generation_mode='ref2va',**kwargs):
            return {'result':({'data_path':'disk'},)}
        prompt={'7':{'class_type':'MiniMaxH3MotionContextDiskFinalDecode','inputs':{'cache':['6',0],'face_refine_enabled':True}},'6':{'class_type':'MiniMaxH3MotionContextDiskJoin','inputs':{'previous_cache':['3',0]}}}
        with patch.dict(sys.modules,{package.__name__:package,spec.name:delivery}):
            model,clip=Model(),Model();wm,wc=weakref.ref(model),weakref.ref(clip)
            handle=execute(model,clip,prompt=prompt,unique_id='3')['result'][0]
            del model,clip;gc.collect()
            self.assertIsNotNone(wm());self.assertIsNotNone(wc())
            join=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='_make_handle')
            env={'Path':Path,'CACHE_VERSION':1}
            exec(compile(ast.Module(body=[join],type_ignores=[]),'<join>','exec'),env)
            inherited=env['_make_handle']('disk','meta',{'segments':[]},'full_batch',previous_cache=handle)
            self.assertEqual(inherited.face_refine_runtime,(wm(),wc()))
            @delivery.capture_final_decode
            def final(cache,face_refine_enabled=False):
                self.assertIsNotNone(cache.face_refine_runtime[0])
                raise RuntimeError('test failure')
            with self.assertRaises(RuntimeError):final(inherited,True)
            gc.collect();self.assertIsNone(wm());self.assertIsNone(wc())
            self.assertEqual(handle.face_refine_runtime,(None,None))
            self.assertEqual(json.loads(json.dumps(handle)),{'data_path':'disk'})

    def test_manager_installs_all_face_dependencies(self):
        required=set((ROOT/'requirements.txt').read_text().splitlines())
        self.assertTrue(set((ROOT/'face_refine'/'requirements.txt').read_text().splitlines()) <= required)
        self.assertIn(str(ROOT/'requirements.txt'), ADAPTER._dependency_message())

    def test_missing_runtime_refs_have_clear_error(self):
        with self.assertRaisesRegex(ValueError,'Run the connected MiniMax H3 Extender'):
            ADAPTER.refine_finished_video('unused.mp4',None,None,None,'{}')

    def test_all_export_paths_use_face_options(self):
        fn = next(n for n in NODE.body if isinstance(n, ast.FunctionDef) and n.name=='export')
        calls = [c for c in ast.walk(fn) if isinstance(c,ast.Call) and getattr(c.func,'id','')=='_finish_final_decode_and_autosave']
        self.assertEqual(len(calls),4)
        for c in calls:
            self.assertTrue(any(k.arg=='face_options' for k in c.keywords))

    def run_pipeline(self, enabled=True, requested=True, relay=True, error=None, relay_error=None, delivery=False, delivery_error=False):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); original=root/'original.mp4'; original.write_bytes(b'original')
            corrected=root/'original_FaceRefine.mp4'; calls=[]; scratch=[]
            prior=root/'previous_export.mp4'; prior.write_bytes(b'previous')
            result={'ui':{'h3_preview_info':[{}], 'h3_video':[{'filename':'neutral.mp4'}]},'result':('original video','editor original')}
            pkg=types.ModuleType('face_integration_test'); pkg.__path__=[]
            mod=types.ModuleType('face_integration_test.face_refine_final')
            def refine(source,data_path,uid,fps,model,clip,vae,settings,workflow,prompt,**kwargs):
                calls.append('face')
                self.assertEqual(source,original)
                self.assertEqual((model,clip,vae),(1,2,3))
                if error: raise error
                original.write_bytes(b'face')
                if delivery:
                    self.assertTrue(kwargs['delivery']['editor'])
                    kwargs['delivery']['result'] = ({'individual_clips_error':'clip write failed'} if delivery_error else
                        {'video_editor_batch':'editor corrected','individual_clips_count':2})
                return 'face video', {'filename':'corrected_preview.mp4'}
            mod.replace_final_with_faces=refine
            mod.clear_face_cache=lambda path:None
            fallback=types.ModuleType(pkg.__name__+'.face_refine_delivery')
            def export_original(*args,**kwargs):
                calls.append('native fallback')
                return {'video_editor_batch':'editor original','individual_clips_count':2}
            fallback.export_original_clips=export_original
            def relay_fn(result, **kw):
                calls.append(('relay',kw['enabled'],kw['final_path']))
                self.assertEqual(kw.get('face_source', False), bool(enabled and not error))
                self.assertEqual(original.read_bytes(), b'face' if enabled and not error else b'original')
                if kw.get('relay_cache_path') is not None:
                    scratch.append(kw['relay_cache_path'].parent)
                    self.assertTrue(scratch[0].is_dir())
                if relay_error: raise relay_error
                if kw['enabled']: result['result']=('relay video',result['result'][1])
                return result
            def save(cache,path,uid,settings,*_):
                calls.append(('save',path,settings))
                return {'project_autosave_path':'saved.ext'}
            ns={'__package__':pkg.__name__, '__name__':pkg.__name__+'.disk', 'Path':Path,'tempfile':tempfile,
                '_LOG':logging.getLogger('face-integration'), '_finish_with_optional_relay':relay_fn,
                '_maybe_auto_save_project':save, '_embed_final_metadata_in_place':lambda *a,**k:None,
                '_relay_preview_temp_path':lambda uid,path:path, '_comfy_media_item':lambda path,*a:{'filename':path.name}}
            fn=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='_finish_final_decode_and_autosave')
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'<finish>','exec'),ns)
            with patch.dict(sys.modules,{pkg.__name__:pkg,mod.__name__:mod,fallback.__name__:fallback}):
                class Handle(dict): pass
                cache=Handle()
                cache.face_refine_runtime=(1,2)
                options=dict(enabled=enabled,requested=requested,vae=3,settings='{}')
                if delivery:options['delivery']={'editor':True,'save':True}
                args=dict(cache=cache,original_path=original,data_path=root/'cache.h3cache',unique_id='1',fps=24,
                    workflow=None,prompt=None,relay_enabled=relay,relay_requested=relay,
                    autosave_settings={'auto_save_project':True,'face_refine_enabled':requested,'face_refine_settings':'{}'},face_options=options)
                if error and type(error).__name__=='InterruptProcessingException':
                    with self.assertRaises(type(error)): ns[fn.name](result,**args)
                else: ns[fn.name](result,**args)
            self.assertEqual(original.read_bytes(),b'face' if enabled and not error else b'original')
            self.assertFalse(corrected.exists())
            self.assertEqual(prior.read_bytes(),b'previous')
            expected_editor = (None if delivery_error else 'editor corrected') if delivery and enabled and not error else 'editor original'
            self.assertEqual(result['result'][1],expected_editor)
            for path in scratch: self.assertFalse(path.exists())
            return result,calls,original,corrected

    def test_face_replaces_normal_output_before_relay_and_archive(self):
        out,calls,original,corrected=self.run_pipeline()
        self.assertEqual(calls[:2],['face',('relay',True,original)])
        self.assertEqual(out['result'][0],'relay video')
        self.assertEqual(out['ui']['h3_video'][0]['filename'],'corrected_preview.mp4')
        self.assertEqual(out['ui']['h3_neutral_video'][0]['filename'],'neutral.mp4')
        self.assertTrue(out['ui']['h3_preview_info'][0]['face_refine_ready'])
        self.assertEqual(calls[-1][1],original)
        self.assertTrue(calls[-1][2].get('relayvsr_cache_allowed',True))
        self.assertTrue(calls[-1][2]['face_refine_enabled'])

    def test_off_or_partial_skips_face(self):
        out,calls,original,_=self.run_pipeline(enabled=False,requested=False,relay=False)
        self.assertEqual(calls[0],('relay',False,original))
        self.assertNotIn('h3_neutral_video',out['ui'])
        self.assertEqual(out['ui']['h3_video'][0]['filename'],'neutral.mp4')
        self.assertEqual(out['result'][0],'original video')
        out,calls,original,_=self.run_pipeline(enabled=False,requested=True,relay=False)
        self.assertEqual(calls[0],('relay',False,original))

    def test_face_off_relay_uses_normal_h3_output(self):
        out,calls,original,_=self.run_pipeline(enabled=False,requested=False,relay=True)
        self.assertEqual(calls[0],('relay',True,original))
        self.assertEqual(out['result'][0],'relay video')
        self.assertEqual(out['ui']['h3_video'][0]['filename'],'neutral.mp4')
        self.assertNotIn('h3_neutral_video',out['ui'])
        self.assertFalse(calls[-1][2]['face_refine_enabled'])
        self.assertTrue(calls[-1][2].get('relayvsr_cache_allowed',True))

    def test_face_only_has_single_canonical_output(self):
        out,calls,original,_=self.run_pipeline(relay=False)
        self.assertEqual(calls[:2],['face',('relay',False,original)])
        self.assertEqual(out['result'][0],'face video')
        self.assertEqual(out['ui']['h3_video'][0]['filename'],'corrected_preview.mp4')

    def test_corrected_delivery_replaces_editor_before_relay_and_save(self):
        out,calls,_,_=self.run_pipeline(delivery=True,relay=True)
        self.assertEqual(out['result'][1],'editor corrected')
        self.assertEqual(out['ui']['h3_preview_info'][0]['individual_clips_count'],2)
        self.assertEqual(calls[-1][0],'save')
        off,_,_,_=self.run_pipeline(delivery=True,enabled=False,requested=False,relay=False)
        self.assertEqual(off['result'][1],'editor original')

    def test_clip_delivery_failure_keeps_face_video_without_stale_editor_batch(self):
        out,calls,_,_=self.run_pipeline(delivery=True,delivery_error=True,relay=False)
        self.assertEqual(out['result'],('face video',None))
        self.assertIn('clip write failed',out['ui']['h3_preview_info'][0]['individual_clips_error'])
        self.assertEqual(calls[-1][0],'save')

    def test_face_failure_keeps_original_and_saves_project(self):
        out,calls,_,_=self.run_pipeline(error=RuntimeError('test error'))
        self.assertEqual(out['result'][0],'original video')
        self.assertEqual(calls[0],'face')
        self.assertEqual(calls[1][0],'save')
        self.assertIn('test error',out['ui']['h3_preview_info'][0]['face_refine_error'])

    def test_face_failure_restores_deferred_native_delivery(self):
        out,calls,_,_=self.run_pipeline(error=RuntimeError('test error'),delivery=True)
        self.assertEqual(calls[:2],['face','native fallback'])
        self.assertEqual(out['result'],('original video','editor original'))
        self.assertEqual(out['ui']['h3_preview_info'][0]['individual_clips_count'],2)
        self.assertEqual(calls[-1][0],'save')

    def test_interrupt_still_saves_original_project(self):
        class InterruptProcessingException(BaseException): pass
        out,calls,_,_=self.run_pipeline(error=InterruptProcessingException())
        self.assertEqual(calls[1][0],'save')
        self.assertEqual(out['result'][0],'original video')

    def test_relay_failure_keeps_corrected_video(self):
        out,calls,_,_=self.run_pipeline(relay_error=RuntimeError('relay failed'))
        self.assertEqual(out['result'][0],'face video')
        self.assertIn('relayvsr_x2_error',out['ui']['h3_preview_info'][0])

if __name__=='__main__': unittest.main()
