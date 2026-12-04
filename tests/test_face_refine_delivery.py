"""CPU/real FFmpeg tests for pre-compression RGB and corrected clip delivery."""
import ast
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
FFMPEG=shutil.which('ffmpeg')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def disk_stubs(root):
    d=types.ModuleType('delivery_test.motion_context_disk')
    tree=ast.parse((ROOT/'motion_context_disk.py').read_text(encoding='utf-8'))
    names={'_concat_video_stream_copy','_write_image_frames','_video_editor_batch_id',
           '_video_editor_legacy_source_id','_video_editor_cache_variants','_video_editor_source_id',
           '_video_editor_source_aliases','_video_editor_project_order','_video_editor_render_id',
           '_video_editor_batch_payload','_full_batch_export_profile_extension'}
    defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    d.__dict__.update(Path=Path,torch=torch,os=os,shutil=shutil,subprocess=subprocess,json=__import__('json'))
    exec(compile(ast.Module(body=defs,type_ignores=[]),'<delivery helpers>','exec'),d.__dict__)
    d._preview_temp_root=lambda:root/'temp'
    d._find_ffmpeg=lambda:FFMPEG
    d._preferred_h264_ffmpeg=lambda x:x
    d._normalize_color_adjustment=lambda x:x or {}
    d._color_is_neutral=lambda x:not x
    d._final_segment_cache_meta_matches=lambda desc,profile,color,path,**kw: Path(path).exists() and not desc.get('dirty')
    d._ref2va_final_segment_cache_path=lambda data,i,profile:root/f'cache_{i}.mkv'
    d.normalize_full_batch_export_profile=lambda p:dict(p)
    d._source_meta=lambda m:m.get('source')
    d._source_frame_count=lambda m:int((m or {}).get('frame_count',0))
    d._video_editor_next_revision=lambda:1
    def args(ffmpeg,codec,crf,preset):
        if codec=='FFV1 lossless':return ['-c:v','ffv1','-level','3','-pix_fmt','gbrp']
        if codec=='H.265 / HEVC':return ['-c:v','libx265','-preset','ultrafast','-crf',str(crf),'-x265-params','pools=1:frame-threads=1:log-level=error','-pix_fmt','yuv420p']
        return ['-c:v','libx264','-preset','fast','-crf',str(crf),'-pix_fmt','yuv420p']
    d._video_reencode_args=args
    pkg=types.ModuleType('delivery_test');pkg.__path__=[]
    engine=types.ModuleType('delivery_test.face_refine');engine.__path__=[]
    io=load('delivery_test.face_refine.video_io',ROOT/'face_refine'/'video_io.py')
    mod=load('delivery_test.face_refine_delivery',ROOT/'face_refine_delivery.py')
    return mod,d,io,{pkg.__name__:pkg,engine.__name__:engine,d.__name__:d,io.__name__:io,mod.__name__:mod}


def frames(n, start=0):
    x=np.arange(n,dtype=np.uint8)[:,None,None,None]+start
    grid=np.arange(32*32*3,dtype=np.uint16).reshape(1,32,32,3)
    return ((x.astype(np.uint16)*17+grid)%256).astype(np.uint8)


def decode(path):
    return subprocess.check_output([FFMPEG,'-v','error','-i',str(path),'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'])


def encode_source(raw,path,n,codec='ffv1'):
    subprocess.run([FFMPEG,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','32x32','-r','24','-i',str(raw),'-f','lavfi','-i','sine=frequency=997:sample_rate=48000', '-map','0:v:0','-map','1:a:0','-frames:v',str(n),'-t',str(n/24),'-c:v',codec,'-pix_fmt','gbrp' if codec=='ffv1' else 'yuv420p','-c:a','flac' if path.suffix=='.mkv' else 'aac',str(path)],check=True)


@unittest.skipUnless(FFMPEG,'real FFmpeg required')
class DeliveryTests(unittest.TestCase):
    def test_prompt_capture_is_specific_to_connected_final_decode(self):
        with tempfile.TemporaryDirectory() as td:
            mod,_,_,mods=disk_stubs(Path(td))
            graph={'7':{'class_type':'MiniMaxH3MotionContextDiskFinalDecode','inputs':{'cache':['3',0],'face_refine_enabled':True}}}
            self.assertTrue(mod.prompt_requests_capture(graph,'3'))
            self.assertFalse(mod.prompt_requests_capture(graph,'4'))
            graph['8']={'class_type':'MiniMaxH3MotionContextDiskJoin','inputs':{'previous_cache':['3',0]}}
            graph['7']['inputs']['cache']=['8',0]
            self.assertTrue(mod.prompt_requests_capture(graph,'3'))
            graph['7']['inputs']['face_refine_enabled']=False
            self.assertFalse(mod.prompt_requests_capture(graph,'3'))
            @mod.capture_final_decode
            def call(face_refine_enabled=False):return mod._CAPTURE.get()
            self.assertTrue(call(True));self.assertFalse(call());self.assertFalse(mod._CAPTURE.get())

    def test_rgb_capture_and_mixed_old_cache_without_vae(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mod,d,io,mods=disk_stubs(root)
            with patch.dict(sys.modules,mods):
                original=frames(7,2); old=frames(9,12)
                data=root/'project.h3cache'; data.write_bytes(b'latents')
                a=root/'cache_0.mkv';b=root/'cache_1.mkv';a.write_bytes(b'cache')
                raw=root/'old.rgb';raw.write_bytes(old.tobytes());encode_source(raw,b,9)
                tensor=torch.from_numpy(original.copy()).float()/255
                mod.capture_rgb(a,tensor,24,{})
                self.assertFalse(mod._rgb_path(a).exists())
                with mod.capture_scope(True):mod.capture_rgb(a,tensor,24,{})
                cap=mod._rgb_path(a);self.assertEqual(cap.read_bytes(),original.tobytes())
                segments=[{'frames':7},{'frames':11,'trim_frames':2}];manifest={'segments':segments}
                seg,prefix,lengths=mod.timeline(data,manifest,24)
                self.assertEqual(lengths,[7,9]);self.assertEqual(prefix,0)
                assembled,used=mod.assemble_rgb(b,data,manifest,{},seg,prefix,lengths,root,32,32,24,lambda:None)
                self.assertEqual(assembled.read_bytes(),original.tobytes()+decode(b));self.assertEqual(used,[cap]);self.assertFalse(cap.exists())
                self.assertEqual(data.read_bytes(),b'latents')
                # Passing raw directly bypasses FFmpeg decode and leaves source immutable.
                with patch.object(io,'run_ffmpeg',side_effect=AssertionError('unexpected source decode')):
                    with io.disk_frames(FFMPEG,b,root,32,32,lambda:None,lazy=True,raw_input=assembled) as (pixels,make,corrected):
                        self.assertEqual(len(pixels),16);out=make();out[0]=0
                    self.assertEqual(assembled.read_bytes(),original.tobytes()+decode(b))
                # A changed exact sidecar invalidates its scratch capture.
                a.write_bytes(b'new cache bytes')
                self.assertNotEqual(mod._rgb_path(a),cap)
                self.assertEqual(mod.assemble_rgb(b,data,manifest,{},seg,prefix,lengths,root,32,32,24,lambda:None),(None,[]))

    def test_real_segment_delivery_pixel_equality_with_clip_zero(self):
        for codec,extension in [('H.264 CPU (libx264)','mp4'),('H.265 / HEVC','mp4'),('FFV1 lossless','mkv')]:
            with self.subTest(codec=codec),tempfile.TemporaryDirectory() as td:
                root=Path(td);mod,d,_,mods=disk_stubs(root)
                with patch.dict(sys.modules,mods):
                    # Prefix and clip lengths deliberately not GOP/second aligned.
                    sizes=[5,7,9]; n=sum(sizes);x=frames(n)
                    raw=root/'corrected.rgb';raw.write_bytes(x.tobytes())
                    source=root/f'original.{extension}';encode_source(raw,source,n,'ffv1' if extension=='mkv' else 'libx264')
                    target=root/f'corrected.{extension}';profile={'codec':codec,'crf':17,'preset':'fast'}
                    delivery=mod.Delivery(root,5,[7,9],profile)
                    delivery.encode(FFMPEG,raw,source,target,32,32,24,root/'ffmpeg.log',lambda:None)
                    combined=decode(root/f'face_segment_0000.{extension}')+b''.join(decode(p) for p in delivery.paths)
                    self.assertEqual(len(combined),n*32*32*3)
                    self.assertEqual(decode(target),combined)
                    if codec=='FFV1 lossless': self.assertEqual(combined,x.tobytes())
                    # Audio packets are copied, not re-encoded in the corrected final.
                    def audio_hash(p):
                        return subprocess.check_output([FFMPEG,'-v','error','-i',str(p),'-map','0:a:0','-c:a','copy','-f','hash','-hash','sha256','-'])
                    self.assertEqual(audio_hash(source),audio_hash(target))
                    self.assertEqual([len(decode(p))//(32*32*3) for p in delivery.paths],[7,9])

    def test_no_faces_cached_full_batch_no_new_encode(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mod,d,io,mods=disk_stubs(root)
            with patch.dict(sys.modules,mods):
                raw=root/'raw.rgb';raw.write_bytes(frames(7).tobytes())
                source=root/'original.mp4';source.write_bytes(b'original')
                clip=root/'cache.mp4';clip.write_bytes(b'clip')
                out=root/'corrected.mp4';delivery=mod.Delivery(root,0,[7],{'codec':'H.264'},original_paths=[clip])
                with patch.object(io,'run_ffmpeg',side_effect=AssertionError('unexpected encoding')):
                    delivery.encode(FFMPEG,raw,source,out,32,32,24,root/'log',lambda:None,unchanged=True,fresh_rgb=True)
                self.assertEqual(out.read_bytes(),source.read_bytes());self.assertEqual(delivery.paths,[clip])

    def test_native_fallback_uses_existing_sidecars_and_no_encode(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); mod,d,io,mods=disk_stubs(root)
            with patch.dict(sys.modules,mods):
                d._preview_temp_root().mkdir()
                data=root/'project.h3cache'; data.write_bytes(b'latent')
                source=root/'original.mp4';source.write_bytes(b'original')
                segments=[{'frames':7},{'frames':11,'trim_frames':2}]
                manifest={'segments':segments}
                d._load_manifest_from_paths=lambda *a:manifest
                paths=[root/'cache_0.mkv',root/'cache_1.mkv']
                for p in paths:p.write_bytes(b'original clip')
                def deliver(engine,*args):
                    self.assertEqual(engine.paths,paths)
                    return {'video_editor_batch':'native','individual_clips_count':2}
                with patch.object(mod.Delivery,'export_clips',deliver), patch.object(io,'run_ffmpeg',side_effect=AssertionError('unexpected encoding')):
                    result=mod.export_original_clips(source,data,24,{}, {}, {'save':True,'editor':True},None,None,'full','192k',allow_decode=False)
                self.assertEqual(result['video_editor_batch'],'native')
                self.assertEqual(source.read_bytes(),b'original')
                self.assertEqual(data.read_bytes(),b'latent')

    def test_frame_mismatch_detected_before_sampling_and_whole_video_saved(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); mod,d,io,mods=disk_stubs(root)
            with patch.dict(sys.modules,mods):
                d._preview_temp_root().mkdir()
                out=root/'output';out.mkdir()
                data=root/'project.h3cache';data.write_bytes(b'latent')
                raw=root/'original.rgb';raw.write_bytes(frames(8).tobytes())
                source=out/'original.mp4';encode_source(raw,source,8,'libx264')
                original=source.read_bytes()
                d._load_manifest_from_paths=lambda *a:{'segments':[{'frames':7}]}
                d._video_output_from_path=lambda p:Path(p)
                d._embed_final_metadata_in_place=lambda *a,**k:None
                d._write_json_atomic=lambda p,v:Path(p).write_text(__import__('json').dumps(v))
                d._comfy_media_item=lambda p,*a:{'filename':Path(p).name}
                relay=types.ModuleType('delivery_test.relayvsr_final')
                relay._h3_cache_identity=lambda *a:{'manifest_sha256':'test'}
                relay._source_digest=lambda p:__import__('hashlib').sha256(Path(p).read_bytes()).hexdigest()
                comfy=types.ModuleType('comfy');comfy.__path__=[]
                mm=types.ModuleType('comfy.model_management');mm.throw_exception_if_processing_interrupted=lambda:None
                adapter=load('delivery_test.face_refine_final',ROOT/'face_refine_final.py')
                adapter.publish_face_preview=lambda *a:{'filename':'preview.mp4'}
                delivery={'save':True,'editor':True}
                profile={'codec':'H.264 CPU (libx264)','crf':17,'preset':'fast'}
                def fake_refine(src,*a,destination,raw_input,encode_callback,**k):
                    self.assertEqual(raw_input.stat().st_size,8*32*32*3)
                    self.assertFalse(encode_callback.__self__.need_clips)
                    self.assertEqual(raw_input.parent.parent,d._preview_temp_root())
                    self.assertEqual(destination.parent.parent,out)
                    encode_callback(FFMPEG,raw_input,source,destination,32,32,24,raw_input.parent/'test.log',lambda:None)
                adapter.refine_finished_video=fake_refine
                with patch.dict(sys.modules,{relay.__name__:relay,'comfy':comfy,mm.__name__:mm}), patch.object(io,'geometry',return_value=(32,32,24)):
                    adapter.replace_final_with_faces(source,data,'1',24,object(),object(),object(),'{}',None,None,profile,delivery=delivery,source_profile=profile,expected_frames=7)
                self.assertEqual(len(decode(source)),8*32*32*3)
                self.assertIn('clip boundaries unavailable',delivery['result']['individual_clips_error'])
                self.assertFalse(list(out.glob('.h3_face_*')))
                self.assertFalse(list(d._preview_temp_root().glob('.h3_face_*')))
                self.assertEqual(data.read_bytes(),b'latent')

    def test_zero_blend_preserves_original_without_decode_or_model(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mod,d,io,mods=disk_stubs(root)
            with patch.dict(sys.modules,mods):
                d._preview_temp_root().mkdir()
                source=root/'original.mp4';source.write_bytes(b'original exact bytes')
                data=root/'project.h3cache';data.write_bytes(b'latent')
                d._load_manifest_from_paths=lambda *a:{'segments':[{'frames':7}]}
                d._video_output_from_path=lambda p:Path(p)
                d._write_json_atomic=lambda p,v:Path(p).write_text(__import__('json').dumps(v))
                relay=types.ModuleType('delivery_test.relayvsr_final');relay._h3_cache_identity=lambda *a:{};relay._source_digest=lambda p:'0'*64
                comfy=types.ModuleType('comfy');comfy.__path__=[]
                mm=types.ModuleType('comfy.model_management');mm.throw_exception_if_processing_interrupted=lambda:None
                adapter=load('delivery_test.face_refine_final',ROOT/'face_refine_final.py')
                adapter.publish_face_preview=lambda *a:{'filename':'preview.mp4'}
                profile={'codec':'H.264 CPU (libx264)','crf':17,'preset':'fast'}
                with patch.dict(sys.modules,{relay.__name__:relay,'comfy':comfy,mm.__name__:mm}), patch.object(io,'geometry',return_value=(32,32,24)),patch.object(adapter,'refine_finished_video',side_effect=AssertionError('unexpected H3')),patch.object(io,'run_ffmpeg',side_effect=AssertionError('unexpected FFmpeg')):
                    adapter.replace_final_with_faces(source,data,'1',24,None,None,None,{'blend':0},None,None,profile,delivery={'save':False,'editor':False},source_profile=profile,expected_frames=7)
                self.assertEqual(source.read_bytes(),b'original exact bytes')

    def test_clip_exports_and_editor_receive_same_corrected_segments(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mod,d,_,mods=disk_stubs(root)
            with patch.dict(sys.modules,mods):
                data=root/'chain_extender_42.h3cache';data.write_bytes(b'latents')
                clips=[root/'correctedA.mp4',root/'correctedB.mp4']
                for p in clips:p.write_bytes(b'corrected')
                profile={'codec':'H.264','crf':17,'preset':'fast'}
                delivery=mod.Delivery(root,0,[7,9],profile);delivery.paths=clips
                segments=[{'clip_id':'A','frames':7},{'clip_id':'B','frames':11,'trim_frames':2}]
                manifest={'segments':segments,'editor_clip_order':['A','B']}
                def audio(ffmpeg,data,segs,count,fps,raw,token,**kwargs):
                    self.assertEqual(segs,segments)
                    for p in kwargs['individual_raw_audio_paths']:Path(p).write_bytes(b'pcm')
                    return 32000,2,0
                def export(ffmpeg,paths,audio,source,p,sr_bitrate,sr,ch,token,**kwargs):
                    self.assertEqual(paths,clips);self.assertTrue(kwargs['save_wav']);self.assertFalse(kwargs['editor_temporary'])
                    directory=root/'exports';directory.mkdir();vids=[];wavs=[]
                    for i,p in enumerate(paths):
                        v=directory/f'{i}.mp4';v.write_bytes(p.read_bytes());vids.append(v)
                        a=directory/f'{i}.wav';a.write_bytes(b'pcm');wavs.append(a)
                    return directory,vids,wavs
                d._write_preview_pcm_audio=audio;d._export_individual_final_clips_from_pcm=export
                result=delivery.export_clips(data,manifest,segments,root/'movie.mp4',24,'192k',None,None,True,True,'incremental')
                self.assertEqual(result['individual_clips_count'],2)
                batch=result['video_editor_batch'];self.assertEqual(batch['sync_mode'],'incremental')
                self.assertEqual([x['clip_id'] for x in batch['clips']],['A','B'])
                self.assertEqual([x['frames'] for x in batch['clips']],[7,9])
                self.assertTrue(all(Path(x['video_path']).read_bytes()==b'corrected' for x in batch['clips']))
                original=d._video_editor_batch_payload(data_path=data,manifest=manifest,segment_paths=[root/'origA',root/'origB'],segments=segments,clip_paths=clips,wav_paths=clips,fps=24,export_profile=profile,sync_mode='incremental')
                self.assertEqual(original['source_id'],batch['source_id'])
                self.assertNotEqual(original['clips'][0]['render_id'],batch['clips'][0]['render_id'])

if __name__=='__main__':unittest.main()
