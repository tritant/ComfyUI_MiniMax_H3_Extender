"""CPU tests: ComfyUI model interfaces are mocked; FFmpeg and torch are real."""
import io
import importlib
from pathlib import Path
import sys
import types
import tempfile
import unittest
import weakref
from unittest.mock import patch
from fractions import Fraction
import shutil
import subprocess
import json
import numpy as np
import torch
import cv2  # load once before patching sys.modules

torch.set_num_threads(1)
# Provide a narrow fake Comfy runtime for development tests only.
package_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(package_dir.parent))

def mod(name):
    m=types.ModuleType(name)
    sys.modules[name]=m
    if '.' in name:
        parent,child=name.rsplit('.',1)
        setattr(sys.modules[parent],child,m)
    return m

comfy=mod('comfy'); comfy.__path__=[]
mm=mod('comfy.model_management')
mm.get_torch_device=mm.intermediate_device=lambda:torch.device('cpu')
mm.throw_exception_if_processing_interrupted=lambda:None
samplers=mod('comfy.samplers')
samplers.KSampler=types.SimpleNamespace(SAMPLERS=['euler'],SCHEDULERS=['simple'])
class FakeGuider:
    def __init__(self,model):self.model_patcher=model
    def inner_set_conds(self,conds):self.conds=conds
    def sample(self,noise,latent,sampler,sigmas,denoise_mask=None,**kwargs):
        # preserve held video frames and modify active ones (fake inference)
        members=latent.unbind(); masks=denoise_mask.unbind()
        return Nested((members[0]+masks[0]*0.1,members[1]))
samplers.CFGGuider=FakeGuider
samplers.sampler_object=lambda x:x
samplers.calculate_sigmas=lambda *a:torch.linspace(1,0,a[-1]+1)
sample=mod('comfy.sample'); sample.prepare_noise=lambda *a:None; sample.fix_empty_latent_channels=lambda m,x,*a:x
nested=mod('comfy.nested_tensor')
class Nested:
    def __init__(self, members):self.members=members
    def unbind(self):return self.members
    def to(self,device):return Nested(tuple(x.to(device) for x in self.members))
nested.NestedTensor=Nested
utils=mod('comfy.utils'); utils.PROGRESS_BAR_ENABLED=False
utils.ProgressBar=lambda n:types.SimpleNamespace(update=lambda x:None)
folders=mod('folder_paths'); folders.models_dir='/nonexistent'
P=package_dir.name
node=importlib.import_module(P+'.node')
video_io=importlib.import_module(P+'.video_io')
planner=importlib.import_module(P+'.planner')
detector=importlib.import_module(P+'.detector')
sched=importlib.import_module(P+'.scheduler')
engine=importlib.import_module(P+'.atlas_engine')
root=importlib.import_module(P)

class FakeVAE:
    def encode(self,images):
        frames,h,w,_=images.shape
        return torch.zeros(1,24,2+(frames-5)//17*5,h//16,w//16)
    def decode(self,v):
        _,_,t,h,w=v.shape
        frames=5+(t-2)//5*17
        return torch.full((frames,h*16,w*16,3),0.7)
class FakeBaseModel:
    def _denoise_mask_conds(self,denoise_mask,latent_shapes):
        return {'denoise_mask':denoise_mask,'audio_mask':'preserve'}
    def scale_latent_inpaint(self,**kwargs):
        return kwargs['latent_image']

class FakeModel:
    def __init__(self, base=None, parent=None, clone_calls=None):
        self.model=base if base is not None else FakeBaseModel()
        self.parent=weakref.ref(parent) if parent is not None else None
        self.clone_calls=clone_calls if clone_calls is not None else []
        self.object_patches={}
    def clone(self):
        child=FakeModel(self.model,self,self.clone_calls)
        child.object_patches=self.object_patches.copy()
        self.clone_calls.append(weakref.ref(child))
        return child
    def add_object_patch(self,name,value):self.object_patches[name]=value
    def get_model_object(self,name):return None

class TestDEV(unittest.TestCase):
    def test_registration(self):
        self.assertFalse(hasattr(root, 'NODE_CLASS_MAPPINGS'))
        required=node.MiniMaxH3FaceRefine.INPUT_TYPES()['required']
        self.assertEqual([required[x][0] for x in ('model','clip','vae','video')],['MODEL','CLIP','VAE','VIDEO'])
        self.assertEqual(node.MiniMaxH3FaceRefine.RETURN_TYPES,('VIDEO',))

    def test_user_preset_defaults(self):
        required=node.MiniMaxH3FaceRefine.INPUT_TYPES()['required']
        expected={'max_faces':10,'min_face_height':12,
                  'max_face_height':180,'confidence':0.20,'crop_factor':2.2,
                  'window_seconds':4.0,'detect_cuts':True,'denoise':0.25,'steps':2,
                  'sampler_name':'euler','scheduler':'simple','seed':42,'blend':1.0,
                  'colour_match':1.0,'filename_prefix':'H3_FaceRefine'}
        self.assertEqual({k:required[k][1]['default'] for k in expected},expected)
        self.assertNotIn('atlas_size',required)
        self.assertNotIn('faces_per_atlas',required)
        self.assertEqual(list(node.MiniMaxH3FaceRefine.INPUT_TYPES()['optional']), ['sigmas'])
        self.assertEqual((node.VAE_TILE_BATCH,node.VAE_TRIM_PADDING,node.VAE_REUSE_IDENTICAL_BLOCKS),(2,True,True))

    def test_legal_windows(self):
        windows=sched.plan_progressive_windows([(0,243)],24,4,.2)
        written=[]
        for w in windows:
            self.assertEqual(w['padded_frames']%17,5)
            self.assertLessEqual(w['padded_frames'],96)
            written.extend(i for i,weight in zip(w['source'],w['weights']) if weight)
        self.assertEqual(written,list(range(243)))

    def _jobs(self,n=100,faces=5):
        data=np.zeros((n,96,180,3),dtype=np.uint8)
        boxes=[[ [8+j*32,20,23+j*32,39] for j in range(faces)] for i in range(n)]
        pick={'frames':n,'boxes':boxes,'confs':[[.9]*faces for _ in range(n)],'segments':[(0,n)]}
        return data, planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.15,9,1.0,.2,2.0,12,.25,False,120,5,17,31)

    def test_five_faces_and_handoff(self):
        _,jobs=self._jobs(n=40)
        seen={}
        for a,t in jobs:
            self.assertEqual(t['atlas_layout'],'1x1')
            self.assertEqual(len(t['multi_face_tracks']),1)
            self.assertEqual(a.shape,(sched.h3_padded_length(t['valid_frames']),384,384,3))
            r=t['multi_face_tracks'][0]
            self.assertEqual(r['origin'],(0,0))
            chain=t['chain_id']
            if chain in seen:
                self.assertEqual(t['handoff_context_frames'],5)
                self.assertTrue(all(w==0 for w in r['weights'][:5]))
            else:
                self.assertEqual(t['handoff_context_frames'],0)
                self.assertGreater(r['weights'][0],0)
            seen[chain]=seen.get(chain,0)+1
            del a
        self.assertEqual(sorted(seen.values()),[1]*5)

    def test_adaptive_canvas_sizes(self):
        self.assertEqual([planner.atlas_canvas(h*2) for h in (12,40,80,120,180,250,350,1000)],
                         [384,384,384,384,480,640,896,1344])
        for side in range(1,2049):
            actual=planner.atlas_canvas(side)
            self.assertTrue(384<=actual<=1344 and actual%32==0)
            if side*1.25<=1344:
                self.assertGreaterEqual(actual,side*1.25)

    def test_individual_atlases_adapt_to_real_track_size_and_preserve_handoff(self):
        n=24
        data=np.zeros((n,640,800,3),dtype=np.uint8)
        boxes=[[[20,40,60,90],[350,40,510,240 if i<22 else 290]] for i in range(n)]
        pick={'frames':n,'boxes':boxes,'confs':[[.9,.9] for _ in range(n)],'segments':[(0,n)]}
        jobs=planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.15,5,1,.2,2.0,12,.25,False,300,5,17,31)
        geometry={}; history={}; corrected=data.copy(); model=FakeModel(); patched,_=engine.H3AcceleratedMultiFaceDenoise.prepare_model(model)
        for a,t in jobs:
            chain=t['chain_id']; size=t['canvas'][0]
            self.assertEqual(tuple(a.shape[1:]),(size,size,3))
            self.assertEqual(t['atlas_cell'],size)
            self.assertEqual(len(t['multi_face_tracks']),1)
            if chain in geometry:
                self.assertEqual(geometry[chain],size)
                self.assertEqual(t['handoff_context_frames'],5)
            geometry[chain]=size
            r=node._sample_atlas(patched,FakeVAE(),[],a,t,history,42,2,'euler','simple',.25,12,300)
            self.assertEqual(tuple(r.shape),tuple(a.shape))
            self.assertEqual(tuple(history[chain][0].shape[-2:]),(size//16,size//16))
            node.merge_atlas(data,corrected,r,t,1,0)
            del a,r
        self.assertEqual(sorted(geometry.values()),[384,640])
        self.assertTrue(corrected[:,40:90,20:60].max()>0)
        self.assertTrue(corrected[:,40:240,350:510].max()>0)
        self.assertEqual(corrected[:,500:,:,:].max(),0)

    def test_debug_selection_matches_tracks_not_windows(self):
        n=24
        data=np.zeros((n,96,180,3),dtype=np.uint8)
        boxes=[[[8,20,23,39],[50,20,70,42]] for _ in range(n)]
        pick={'frames':n,'boxes':boxes,'confs':[[.9,.9] for _ in range(n)],'segments':[(0,n)]}
        entries=[]
        jobs=planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.15,9,1,.2,2.0,12,.25,False,120,5,17,31,debug_selected=lambda i,num,box: entries.append((i,num,tuple(box))))
        count=0
        for atlas,transform in jobs:
            count+=1
            del atlas
        self.assertEqual(count,2)
        self.assertEqual(len(entries),n*2)
        self.assertEqual({num for _,num,_ in entries},{1,2})
        self.assertEqual({box for _,_,box in entries},{tuple(x) for x in boxes[0]})

    def test_face_jobs_trim_empty_edges_and_merge_at_original_indices(self):
        n=100
        data=np.zeros((n,96,180,3),dtype=np.uint8)
        a,b=[8,20,23,39],[100,20,120,45]
        # A disappears temporarily, then returns. B enters very late.
        boxes=[([a] if 10<=i<20 or 30<=i<40 else [])+
               ([b] if 80<=i<90 else []) for i in range(n)]
        pick={'frames':n,'boxes':boxes,'confs':[[.9]*len(x) for x in boxes],'segments':[(0,n)]}
        entries=[]; corrected=data.copy(); seen=[]
        jobs=planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.15,9,1,.2,2.0,12,.25,False,120,5,17,31,debug_selected=lambda i,num,box: entries.append((i,num)))
        for atlas,t in jobs:
            record=t['multi_face_tracks'][0]; valid=t['valid_frames']; source=t['source'][:valid]
            self.assertEqual(source,list(range(source[0],source[-1]+1)))
            self.assertEqual(t['source_frames'],n)
            self.assertEqual(t['window_total'],1)
            self.assertEqual(t['handoff_context_frames'],0)
            self.assertEqual(t['frames'],sched.h3_padded_length(valid))
            self.assertEqual(t['source'][valid:],[source[-1]]*(t['frames']-valid))
            self.assertTrue(all(w==0 for w in record['weights'][valid:]))
            self.assertEqual({i for i,w in zip(source,record['weights']) if w>0},
                             {i for i,num in entries if num==t['face_index']})
            seen.append((source[0],source[-1],valid))
            node.merge_atlas(data,corrected,torch.full_like(atlas,.7),t,1,0)
            del atlas
        self.assertEqual(sorted(seen),[(10,39,30),(80,89,10)])
        self.assertEqual(set(np.flatnonzero(corrected.max(axis=(1,2,3)))),
                         set(range(10,20))|set(range(30,40))|set(range(80,90)))

    def test_face_span_long_handoff_and_late_short_face(self):
        n=440
        data=np.zeros((n,80,160,3),dtype=np.uint8)
        a,b=[8,20,23,39],[100,20,120,45]
        boxes=[([a] if 20<=i<420 else [])+([b] if 410<=i<430 else []) for i in range(n)]
        pick={'frames':n,'boxes':boxes,'confs':[[.9]*len(x) for x in boxes],'segments':[(0,n)]}
        seen={}
        # Reduce the atlas geometry only in this test to exercise long spans
        # without allocating hundreds of MiB of mock RGB tensors.
        with patch.object(planner,'atlas_canvas',return_value=32):
            jobs=planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.15,9,1,.2,2.0,12,.25,False,120,5,17,31)
            for atlas,t in jobs:
                self.assertLessEqual(t['frames'],362)
                self.assertEqual(t['frames']%17,5)
                seen.setdefault(t['chain_id'],[]).append(t)
                del atlas
        long,short=sorted(seen.values(),key=len,reverse=True)
        self.assertEqual(len(long),2)
        self.assertEqual(len(short),1)
        self.assertEqual([x['window_number'] for x in long],[1,2])
        self.assertEqual([x['window_total'] for x in long],[2,2])
        self.assertEqual(long[1]['handoff_context_frames'],5)
        self.assertEqual(long[1]['source'][:5],long[0]['source'][long[0]['valid_frames']-5:long[0]['valid_frames']])
        self.assertEqual([i for t in long for i,w in zip(t['source'],t['multi_face_tracks'][0]['weights']) if w>0],list(range(20,420)))
        self.assertEqual(short[0]['source'][:short[0]['valid_frames']],list(range(410,430)))
        self.assertEqual(short[0]['window_total'],1)

    def test_tracker_recovers_same_face_after_occlusion(self):
        box = [20, 20, 40, 50]
        boxes = [[box] if i < 10 or i >= 25 else [] for i in range(40)]
        tracks = sched.build_tracks(boxes, [[.9]*len(b) for b in boxes], [(0,40)], 512,768)
        self.assertEqual(len(tracks),1)
        self.assertEqual(sum(tracks[0].detected),25)
        self.assertFalse(any(tracks[0].detected[10:25]))

    def test_tracker_does_not_recover_across_cuts_or_distant_faces(self):
        a, b = [20,20,40,50], [250,20,270,50]
        boxes = [[a] if i<10 else [] if i<20 else [b] for i in range(30)]
        self.assertEqual(len(sched.build_tracks(boxes,[[.9]*len(x) for x in boxes],[(0,30)],512,768)),2)
        boxes = [[a] for _ in range(30)]
        self.assertEqual(len(sched.build_tracks(boxes,[[.9] for _ in boxes],[(0,15),(15,30)],512,768)),2)

    def test_tracker_ambiguous_recovery_does_not_merge(self):
        a,b,c = [20,20,40,50],[40,20,60,50],[30,20,50,50]
        boxes = [[a,b] if i<10 else [] if i<20 else [c] for i in range(30)]
        tracks = sched.build_tracks(boxes,[[.9]*len(x) for x in boxes],[(0,30)],512,768)
        self.assertEqual(len(tracks),3)

    def test_tracker_filters_transient_detection_and_respects_user_limit(self):
        a,b = [20,20,40,50],[100,20,120,50]
        boxes = [[a,b] if i==10 else [a] for i in range(30)]
        tracks = sched.build_tracks(boxes,[[.9]*len(x) for x in boxes],[(0,30)],512,768)
        sched.score_tracks(tracks,512,768,max_faces=32,min_face_height_px=12,min_visibility_ratio=.25,clear_face_height_px=300,skip_clear_faces=False)
        self.assertEqual(sum(t.selected for t in tracks),1)
        self.assertEqual(sum(t.detected.count(True)==1 for t in tracks),1)
        boxes = [[[20+j*40,20,40+j*40,50] for j in range(12)] for _ in range(6)]
        tracks = sched.build_tracks(boxes,[[.9]*len(x) for x in boxes],[(0,6)],512,768)
        sched.score_tracks(tracks,512,768,max_faces=32,min_face_height_px=12,min_visibility_ratio=.25,clear_face_height_px=300,skip_clear_faces=False)
        self.assertEqual(sum(t.selected for t in tracks),12)

    def test_five_largest_then_original_score(self):
        heights = [20, 80, 14, 60, 25, 100, 40, 35, 50, 30, 45, 70, 180, 8]
        boxes = [[(j*100, 10, j*100+max(8,h*.7), 10+h)
                  for j,h in enumerate(heights)] for _ in range(6)]
        tracks = sched.build_tracks(boxes, [[.9]*len(heights) for _ in boxes], [(0,6)], 1600, 768)
        opts = dict(min_face_height_px=12,min_visibility_ratio=.25,clear_face_height_px=180,skip_clear_faces=False)
        largest = [5,1,11,3,8]
        for limit in (0,1,3,5,7,10,32):
            sched.score_tracks(tracks,1600,768,max_faces=limit,**opts)
            chosen = sorted((t for t in tracks if t.selected), key=lambda t:t.selection_rank)
            self.assertEqual(len(chosen), min(limit,12))
            self.assertEqual([t.track_id for t in chosen[:5]], largest[:min(5,limit)])
            rest = sorted((t for t in tracks if t.track_id < 12 and t.track_id not in largest),key=lambda t:(-t.score,t.track_id))
            self.assertEqual([t.track_id for t in chosen[5:]], [t.track_id for t in rest[:max(0,limit-5)]])
            self.assertEqual(len(set(t.track_id for t in chosen)),len(chosen))
            self.assertFalse(any(t.track_id>=12 for t in chosen))

    def test_planner_numbers_follow_size_priority(self):
        heights = [18, 30, 24, 42, 36, 54]
        n=5; data=np.zeros((n,128,480,3),dtype=np.uint8)
        boxes=[[(j*75+8,15,j*75+8+h*.7,15+h) for j,h in enumerate(heights)] for _ in range(n)]
        pick={'frames':n,'boxes':boxes,'confs':[[.9]*len(heights) for _ in range(n)],'segments':[(0,n)]}
        debug=[]
        jobs=planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.2,5,4,.2,2.2,12,.25,False,180,5,17,31,debug_selected=lambda i,num,box:debug.append((i,num,box)))
        self.assertEqual(sum(1 for _ in jobs),5)
        self.assertEqual([(num,box[3]-box[1]) for i,num,box in debug if i==0],list(enumerate(sorted(heights,reverse=True)[:5],1)))

    def test_no_faces(self):
        data,jobs=self._jobs(n=5,faces=0)
        self.assertEqual(list(jobs),[])

    def test_strict_large_guard(self):
        data=np.zeros((5,160,160,3),np.uint8)
        boxes=[[[10,10,40,130]] for _ in range(5)]
        pick={'frames':5,'boxes':boxes,'confs':[[.9]]*5,'segments':[(0,5)]}
        jobs=planner.AtlasPlanner().iter_jobs(video_io.DiskImages(data),pick,24,None,.15,9,1,.2,2.0,12,.25,False,120,5,17,31)
        self.assertEqual(list(jobs),[])

    def test_scan_filters_and_cpu(self):
        result=types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=torch.tensor([[0.,0.,20.,20.],[0,0,100,130],[0,0,4,4]]),conf=torch.tensor([.9,.9,.9])))
        fake=types.SimpleNamespace(predict=lambda *a,**kw:[result])
        boxes,confs,segs=detector.scan(np.zeros((3,160,160,3),np.uint8),fake,.15,12,120,24,False,lambda:None)
        self.assertEqual([len(x) for x in boxes],[1,1,1]); self.assertEqual(segs,[(0,3)])

    def test_scan_cuda_batches_preserve_order_and_filters(self):
        images=np.stack([np.full((32,32,3),i,np.uint8) for i in range(19)])
        calls=[]; updates=[]
        def predict(batch,**kw):
            calls.append((len(batch),kw))
            return [types.SimpleNamespace(boxes=types.SimpleNamespace(
                xyxy=torch.tensor([[float(im[0,0,0]),0,30,20],[0,0,30,150]]),
                conf=torch.tensor([.9,.9]))) for im in batch]
        boxes,confs,segs=detector.scan(images,types.SimpleNamespace(predict=predict),.15,12,120,24,False,lambda:None,
            types.SimpleNamespace(update=updates.append),device='cuda:0',batch_size=8)
        self.assertEqual([x[0] for x in calls],[8,8,3])
        self.assertTrue(all(x[1]['device']=='cuda:0' and x[1]['imgsz']==1280 and x[1]['half'] is False for x in calls))
        self.assertEqual([b[0][0] for b in boxes],list(range(19)))
        self.assertEqual(updates,[1]*19);self.assertEqual(segs,[(0,19)])

    def test_scan_rejects_missing_batch_results(self):
        with self.assertRaisesRegex(RuntimeError,'unexpected number'):
            detector.scan(np.zeros((3,32,32,3),np.uint8),types.SimpleNamespace(predict=lambda *a,**kw:[]),.15,12,120,24,False,lambda:None,device='cuda:0',batch_size=8)

    def test_direct_clone_and_patch_isolation(self):
        model=FakeModel()
        patched, note=engine.H3AcceleratedMultiFaceDenoise.prepare_model(model)
        self.assertEqual(len(model.clone_calls),1)
        self.assertIs(patched.parent(),model)
        self.assertIs(patched.model,model.model)
        self.assertEqual(model.object_patches,{})
        self.assertEqual(set(patched.object_patches),{'_denoise_mask_conds','scale_latent_inpaint'})
        self.assertEqual(patched.object_patches['_denoise_mask_conds']('mask',None),{'audio_mask':'preserve'})
        with patch.dict(sys.modules,{'comfy.ldm':types.ModuleType('comfy.ldm'),'comfy.ldm.minimax':types.ModuleType('comfy.ldm.minimax'),'comfy.ldm.minimax.model':types.ModuleType('comfy.ldm.minimax.model')}):
            value=object()
            self.assertIs(patched.object_patches['scale_latent_inpaint'](None,None,value),value)
        ref=weakref.ref(patched)
        del patched
        self.assertIsNone(ref())

    def test_sample_and_merge_mock(self):
        original,jobs=self._jobs(n=24,faces=1)
        corrected=original.copy(); history={}
        model=FakeModel()
        patched,_=engine.H3AcceleratedMultiFaceDenoise.prepare_model(model)
        for a,t in jobs:
            r=node._sample_atlas(patched,FakeVAE(),[],a,t,history,42,4,'euler','simple',.55,12,120)
            self.assertEqual(tuple(r.shape),tuple(a.shape))
            node.merge_atlas(original,corrected,r,t,1,0)
            self.assertEqual(next(iter(history.values()))[0].shape[-3],2)
            del a,r
        self.assertTrue(corrected[:,20:39,8:23].max()>0)
        self.assertEqual(corrected[:,80:,:,:].max(),0)
        self.assertEqual(original.max(),0)
        self.assertEqual(len(model.clone_calls),1)

    def test_detector_existing_no_network(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ultralytics/bbox'/detector.MODEL_NAME;p.parent.mkdir(parents=True);p.write_bytes(b'local')
            with patch.object(detector.urllib.request,'urlopen',side_effect=AssertionError('network')):
                self.assertEqual(detector.ensure_detector(types.SimpleNamespace(models_dir=d,get_full_path=lambda *a:None)),p)

    def test_detector_download_atomic(self):
        class Response(io.BytesIO):
            headers={'Content-Length':str(1048580)}
        with tempfile.TemporaryDirectory() as d:
            data=b'PK\x03\x04'+b'a'*1048576
            fp=types.SimpleNamespace(models_dir=d,get_full_path=lambda *a:None)
            with patch.object(detector.urllib.request,'urlopen',return_value=Response(data)):
                p=detector.ensure_detector(fp)
            self.assertEqual(p.read_bytes(),data);self.assertEqual(list(p.parent.glob('*.part')),[])

    def test_failed_detector_download_removed(self):
        class Response(io.BytesIO):headers={}
        with tempfile.TemporaryDirectory() as d:
            fp=types.SimpleNamespace(models_dir=d,get_full_path=lambda *a:None)
            with patch.object(detector.urllib.request,'urlopen',return_value=Response(b'bad')):
                with self.assertRaises(RuntimeError):detector.ensure_detector(fp)
            self.assertFalse(any(Path(d).rglob('*.part')))
            self.assertFalse(any(Path(d).rglob('*.pt')))

    def test_unique_output_paths(self):
        with tempfile.TemporaryDirectory() as d:
            a=video_io.output_path(d,'../bad');b=video_io.output_path(d,'../bad')
            self.assertNotEqual(a,b);self.assertEqual(a.parent,Path(d)/'FaceRefine')
            self.assertNotIn('..',a.name)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg missing')
    def test_disk_video_and_audio_copy(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);source=d/'source.mp4';target=d/'output.mp4';ff=shutil.which('ffmpeg')
            subprocess.run([ff,'-v','error','-y','-f','lavfi','-i','testsrc2=size=128x96:rate=24:duration=1','-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=1','-c:v','libx264','-c:a','aac',str(source)],check=True)
            with video_io.disk_frames(ff,source,d,128,96,lambda:None) as (a,b,raw):
                self.assertEqual(a.shape,(24,96,128,3)); b[0,:20,:20]=255;b.flush()
                video_io.encode(ff,raw,source,target,128,96,Fraction(24,1),d/'enc.log',lambda:None)
            probe=lambda x:json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(x)]))['streams']
            a,b=probe(source),probe(target)
            self.assertEqual(b[0]['nb_frames'],'24');self.assertEqual(b[0]['width'],128);self.assertEqual(b[0]['height'],96);self.assertEqual(b[0]['r_frame_rate'],'24/1')
            self.assertEqual(a[1]['codec_name'],b[1]['codec_name']);self.assertEqual(a[1]['sample_rate'],b[1]['sample_rate'])
            audio_hash=lambda x:subprocess.check_output([ff,'-v','error','-i',str(x),'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','-'])
            self.assertEqual(audio_hash(source),audio_hash(target))

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg missing')
    def test_full_node_mock_inference(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/'input.mp4'; ff=shutil.which('ffmpeg')
            subprocess.run([ff,'-v','error','-y','-f','lavfi','-i','color=gray:size=128x96:rate=24:duration=1','-c:v','libx264',str(source)],check=True)
            class FakeVideo:
                def __init__(self,path):self.path=str(path)
                def get_dimensions(self):return (128,96)
                def get_frame_rate(self):return Fraction(24,1)
                def get_stream_source(self):return self.path
            result=types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=torch.tensor([[16.,20.,32.,38.]]),conf=torch.tensor([.9])))
            fake_yolo=types.SimpleNamespace(predict=lambda *a,**kw:[result]); ultralytics=types.ModuleType('ultralytics'); ultralytics.YOLO=lambda p:fake_yolo
            model=FakeModel();calls=[]; used_models=[]; phases=[]
            class RecordingVAE(FakeVAE):
                def encode(self,images): phases.append('encode');return super().encode(images)
                def decode(self,v): phases.append('decode');return super().decode(v)
            vae=RecordingVAE()
            class RecordingGuider(FakeGuider):
                def sample(self,*a,**kw):
                    phases.append('sample')
                    used_models.append(weakref.ref(self.model_patcher))
                    self.assert_parent()
                    return super().sample(*a,**kw)
                def assert_parent(self):
                    if self.model_patcher.parent() is not model:
                        raise AssertionError('not a direct child of input model')
            clip=types.SimpleNamespace(tokenize=lambda *a,**k:[],encode_from_tokens_scheduled=lambda t:calls.append(1) or [])
            folders.get_output_directory=lambda:str(d/'out');folders.get_temp_directory=lambda:str(d/'temp');folders.get_user_directory=lambda:str(d/'user')
            weights=d/'model.pt';weights.write_bytes(b'local')
            with patch.dict(sys.modules,{'ultralytics':ultralytics}),patch.object(detector,'ensure_detector',return_value=weights),patch.object(video_io,'native_video',side_effect=FakeVideo),patch.object(samplers,'CFGGuider',RecordingGuider):
                result=node.MiniMaxH3FaceRefine().run(model,clip,vae,FakeVideo(source),9,12,120,.15,2.2,1,False,.55,4,'euler','simple',42,.9,0,'Test',output_override=d/'input_FaceRefine.mp4')
            self.assertEqual(phases,sorted(phases,key=['encode','sample','decode'].index))
            self.assertEqual(phases.count('encode'),phases.count('sample'))
            self.assertEqual(phases.count('sample'),phases.count('decode'))
            self.assertEqual(len(calls),1)
            self.assertEqual(len(used_models),1)
            self.assertEqual(len(model.clone_calls),1)
            self.assertTrue(all(ref is model.clone_calls[0] for ref in used_models))
            self.assertIsNone(model.clone_calls[0]())
            self.assertEqual(model.object_patches,{})
            output=Path(result['result'][0].path)
            self.assertTrue(output.is_file());self.assertEqual(output,d/'input_FaceRefine.mp4')
            self.assertEqual(result['ui']['h3_face_refine_video'][0]['filename'],output.name)
            self.assertEqual(list((d/'temp'/'h3_face_refine').iterdir()),[])
            self.assertFalse(any((d/'out').rglob('*.partial.mp4')))

    def test_roi_against_original_full_frame(self):
        core=importlib.import_module(P+'.core')
        rng=np.random.default_rng(42)
        n,W,H,cell=7,640,960,384
        original=rng.integers(0,256,(n,H,W,3),dtype=np.uint8)
        atlas=torch.from_numpy(rng.random((n,cell,cell,3),dtype=np.float32))
        boxes=[(0.0,0.0,32.2,32.2),(601.5,923.5,38.5,36.5),(240.3,425.9,68.3,68.3),(0,904,56,56),(345.5,606.6,76.1,76.1),(350,220,20.3,20.3),(500,570,42,42)]
        rects=[(96.,87.,153.,180.)]*n
        weights=[1.,.4,0.,.9,.2,1.,.8]
        transform={'valid_frames':n,'atlas_cell':cell,'src_size':(W,H),'source':list(range(n)),'crop_factor':2.5,'multi_face_tracks':[{'origin':(0,0),'boxes':boxes,'face_rect':rects,'detected':[True]*n,'weights':weights}]}
        for cm in (0.,.5,1.):
            for blend in (.6,1.):
                expected=original.copy(); actual=original.copy()
                indices=[i for i in range(n) if weights[i]>0]
                for start in range(0,len(indices),2):
                    ids=indices[start:start+2]
                    base=torch.from_numpy(original[ids].copy()).float()/255
                    single={'boxes':[boxes[i] for i in ids],'canvas':(cell,cell),'src_size':(W,H),'frames':len(ids),'source':list(range(len(ids))),'face_rect':[rects[i] for i in ids],'weights':[weights[i] for i in ids]}
                    patch=core.H3FaceStitch().run(base,atlas[ids],single,'face_only',12,6,cm,blend,'fade_out')[0]
                    existing=torch.from_numpy(expected[ids].copy()).float()/255
                    expected[ids]=((existing+patch-base).clamp(0,1)*255).round().byte().numpy()
                node.merge_atlas(original,actual,atlas,transform,blend,cm)
                delta=np.abs(actual.astype(np.int16)-expected.astype(np.int16))
                self.assertLessEqual(delta.max(),1)
                self.assertLess(np.count_nonzero(delta),delta.size*.001)
                self.assertTrue(np.array_equal(actual[2],original[2]))

    def test_batched_affine_matches_single(self):
        core=importlib.import_module(P+'.core')
        images=torch.rand(4,96,120,3,generator=torch.Generator().manual_seed(7))
        boxes=[(0.1,2.2,34.4,34.4),(30.3,40.5,50.,50.),(0,0,96,96),(75.3,65,21.5,21.5)]
        expected=torch.cat([core._affine_crop(images[i:i+1],b,128,128) for i,b in enumerate(boxes)])
        torch.testing.assert_close(core._affine_crop_batch(images,boxes,128,128),expected,rtol=0,atol=1e-5)

    def test_detection_cache_key_and_filter(self):
        cache=importlib.import_module(P+'.detection_cache')
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/'a.mp4'; model=d/'yolo.pt'
            source.write_bytes(b'video');model.write_bytes(b'weights')
            def key(conf=.1): return cache.key_for(source,model,conf,24,False,'cpu',(64,64,2),lambda:None)
            k=key(); self.assertNotEqual(k,key(.2))
            value=([[[0,0,15,20],[0,0,40,50]],[]],[[.4,.8],[]],[(0,2)])
            cache.save(d/'cache',k,value)
            found=cache.load(d/'cache',k,2)
            self.assertEqual(cache.filter_size(found,12,30)[0],[[[0,0,15,20]],[]])
            self.assertIsNone(cache.load(d/'cache',k,3))
            source.write_bytes(b'other'); self.assertNotEqual(k,key())
            (d/'cache'/ (k+'.json')).write_text('invalid')
            self.assertIsNone(cache.load(d/'cache',k,2))

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg missing')
    def test_lazy_cache_no_copy_until_requested(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/'input.mp4'; ff=shutil.which('ffmpeg')
            subprocess.run([ff,'-v','error','-y','-f','lavfi','-i','color=gray:size=128x96:rate=24:duration=1','-c:v','libx264',str(source)],check=True)
            with video_io.disk_frames(ff,source,d,128,96,lambda:None,lazy=True) as (a,make,bpath):
                self.assertFalse(bpath.exists()); b=make();self.assertIs(b,make());self.assertTrue(np.array_equal(a,b))

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg missing')
    def test_cached_rerun_and_blend_zero(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/'input.mp4'; ff=shutil.which('ffmpeg')
            subprocess.run([ff,'-v','error','-y','-f','lavfi','-i','color=gray:size=128x96:rate=24:duration=1','-c:v','libx264',str(source)],check=True)
            class FakeVideo:
                def __init__(self,path):self.path=str(path)
                def get_dimensions(self):return (128,96)
                def get_frame_rate(self):return Fraction(24,1)
                def get_stream_source(self):return self.path
            calls=[]
            result=types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=torch.tensor([[16.,20.,32.,38.]]),conf=torch.tensor([.9])))
            def predict(batch,**kw):
                calls.append(1);return [result]*len(batch)
            ultralytics=types.ModuleType('ultralytics');ultralytics.YOLO=lambda p:types.SimpleNamespace(predict=predict)
            model=FakeModel();vae=FakeVAE();clip=types.SimpleNamespace(tokenize=lambda *a,**k:[],encode_from_tokens_scheduled=lambda t:[])
            folders.get_output_directory=lambda:str(d/'out');folders.get_temp_directory=lambda:str(d/'temp');folders.get_user_directory=lambda:str(d/'user')
            weights=d/'model.pt';weights.write_bytes(b'local')
            def run(minheight=12,blend=1.):
                return node.MiniMaxH3FaceRefine().run(model,clip,vae,FakeVideo(source),5,minheight,120,.1,2.2,1,False,.25,2,'euler','simple',42,blend,0,'Test')
            with patch.dict(sys.modules,{'ultralytics':ultralytics}),patch.object(detector,'ensure_detector',return_value=weights),patch.object(video_io,'native_video',side_effect=FakeVideo):
                first=run();count=len(calls);self.assertEqual(count,24)
                self.assertEqual(len(list((d/'user'/'h3_face_refine'/'detection_cache').glob('*.json'))),1)
                # Simulate ComfyUI's startup cleanup: user cache must survive.
                shutil.rmtree(d/'temp')
                second=run(minheight=19);self.assertEqual(len(calls),count)
                self.assertEqual(Path(second['result'][0].path).read_bytes(),source.read_bytes())
                with patch.object(video_io,'disk_frames',side_effect=AssertionError('must not decode')):
                    third=run(blend=0.)
                self.assertEqual(Path(third['result'][0].path).read_bytes(),source.read_bytes())
                self.assertEqual(len(calls),count)
            self.assertNotEqual(first['result'][0].path,second['result'][0].path)

    def test_source_file_semantics(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'orig.mp4';p.write_bytes(b'abc')
            plain=types.SimpleNamespace(get_stream_source=lambda:str(p))
            self.assertEqual(video_io.source_file(plain,d),p)
            trim=types.SimpleNamespace(get_stream_source=lambda:str(p),get_active_trim_window=lambda:(1,2),save_to=lambda q:Path(q).write_bytes(b'trim'))
            self.assertEqual(video_io.source_file(trim,d).read_bytes(),b'trim')

class TestVAEAcceleration(unittest.TestCase):
    def setUp(self):
        self.accel=importlib.import_module(P+'.vae_accel')

    def _model(self):
        # A tiny deterministic causal encoder, independent across time chunks.
        class Tiny:
            def split_tiles(self,length): return [0,length//2],[length//2]*2,[0]
            def _encode_moments(self,x): return x[:,:,::4]*2
            def _normalize_pixels(self,x): return x*0.5
            def tiled_encode(self,x):
                y,h,_=self.split_tiles(x.shape[-2]); w,l,_=self.split_tiles(x.shape[-1])
                return torch.cat([torch.cat([self._encode_moments(x[...,i:i+n,j:j+m]) for j,m in zip(w,l)],-1) for i,n in zip(y,h)],-2)
            def _adaptive_encode(self,x): return self.tiled_encode(x)
            def encode_temporal(self,x,device):
                parts=[]
                for i in range(0,x.shape[2],17):
                    y=x[:,:,i:i+17].to(device)
                    if y.shape[2]<17: y=torch.cat((y,y[:,:,-1:].expand(-1,-1,17-y.shape[2],-1,-1)),2)
                    parts.append(self._adaptive_encode(self._normalize_pixels(y)))
                return torch.cat(parts,2)[:,:,:-3]
        return Tiny()

    def test_scoped_patch_spatial_temporal_equivalence(self):
        m=self._model(); x=torch.rand(1,3,39,8,8)
        ref=m.encode_temporal(x,'cpu')
        with patch.object(self.accel,'native_model',return_value=m):
            sess=self.accel.EncoderSession(object(),2,True,True)
        with patch.object(sess,'_can_batch',return_value=True):
            with sess.patch():
                a=m.encode_temporal(x,'cpu')
                b=m.encode_temporal(x,'cpu')
                self.assertEqual(sess.hits,3)
                self.assertGreater(sess.batch_calls,0)
                self.assertEqual(sess.trimmed,0) # first short block was also checked at full length
                changed=x.clone();changed[:,:,-1:]+=1
                c=m.encode_temporal(changed,'cpu');self.assertEqual(sess.trimmed,12)
            self.assertTrue(torch.equal(a,ref)); self.assertTrue(torch.equal(b,ref))
        self.assertNotIn('tiled_encode',vars(m)); self.assertNotIn('encode_temporal',vars(m)); self.assertNotIn('_encode_moments',vars(m))
        sess.finish(); self.assertEqual(sess.block_bytes,0)

    def test_patch_restored_on_interrupt(self):
        m=self._model()
        with patch.object(self.accel,'native_model',return_value=m): sess=self.accel.EncoderSession(object())
        with self.assertRaises(RuntimeError):
            with sess.patch(): raise RuntimeError('interrupted')
        self.assertEqual(vars(m),{})

    def test_padding_validation_falls_back(self):
        m=self._model(); x=torch.rand(1,3,22,8,8)
        native=m._encode_moments
        m._encode_moments=lambda v:native(v)+(1 if v.shape[2]==5 else 0)
        ref=m.encode_temporal(x,'cpu')
        with patch.object(self.accel,'native_model',return_value=m): sess=self.accel.EncoderSession(object(),1,True,False)
        with sess.patch(): result=m.encode_temporal(x,'cpu')
        self.assertTrue(torch.equal(ref,result)); self.assertFalse(sess.trim)

    def test_batch_numeric_fallback(self):
        with patch.object(self.accel,'native_model',return_value=None): sess=self.accel.EncoderSession(object(),2)
        x=torch.ones(1,1,2,2,2)
        out=sess._encode_group(lambda a:a+float(a.shape[0]),[x,x])
        self.assertEqual(sess.batch,1);self.assertTrue(all(torch.equal(t,x+1) for t in out))

    def test_batch_oom_reduces_and_no_illegal_memory_retry(self):
        sess=self.accel.EncoderSession(object(),4)
        x=torch.ones(1,1,2,2,2)
        def encode(t):
            if t.shape[0]>2: raise torch.cuda.OutOfMemoryError('test')
            return t*2
        with patch.object(mm,'soft_empty_cache',create=True): out=sess._encode_group(encode,[x]*4)
        self.assertEqual(sess.batch,2);self.assertEqual(len(out),4)
        self.assertTrue(all(torch.equal(t,x*2) for t in out))
        def broken(t): raise RuntimeError('CUDA illegal memory access')
        with self.assertRaisesRegex(RuntimeError,'illegal memory'): sess._encode_group(broken,[x,x])

    def test_block_digest_pixel_dtype(self):
        a=torch.zeros(5,16,16,3); b=a.clone(); b[0,0,0,0]=1
        self.assertNotEqual(self.accel.tensor_digest(a),self.accel.tensor_digest(b))
        self.assertEqual(self.accel.tensor_digest(a),self.accel.tensor_digest(a.clone()))
        self.assertNotEqual(self.accel.tensor_digest(a),self.accel.tensor_digest(a.half()))
        self.accel.tensor_digest(torch.tensor(1.,dtype=torch.bfloat16))

    def test_node_rerun_reencodes_without_persistent_latent_cache(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/'input.mp4'; ff=shutil.which('ffmpeg')
            subprocess.run([ff,'-v','error','-y','-f','lavfi','-i','color=gray:size=128x96:rate=24:duration=1','-c:v','libx264',str(source)],check=True)
            class FakeVideo:
                def __init__(self,path):self.path=str(path)
                def get_dimensions(self):return (128,96)
                def get_frame_rate(self):return Fraction(24,1)
                def get_stream_source(self):return self.path
            calls={'encode':0,'sample':0,'decode':0}
            class RecordingVAE(FakeVAE):
                def encode(self,images):calls['encode']+=1;return super().encode(images)
                def decode(self,v):calls['decode']+=1;return super().decode(v)
            class RecordingGuider(FakeGuider):
                def sample(self,*a,**kw):calls['sample']+=1;return super().sample(*a,**kw)
            result=types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=torch.tensor([[16.,20.,32.,38.]]),conf=torch.tensor([.9])))
            ultralytics=types.ModuleType('ultralytics');ultralytics.YOLO=lambda p:types.SimpleNamespace(predict=lambda batch,**kw:[result]*len(batch))
            model=FakeModel();vae=RecordingVAE();clip=types.SimpleNamespace(tokenize=lambda *a,**k:[],encode_from_tokens_scheduled=lambda t:[])
            folders.get_output_directory=lambda:str(d/'out');folders.get_temp_directory=lambda:str(d/'temp');folders.get_user_directory=lambda:str(d/'user')
            weights=d/'model.pt';weights.write_bytes(b'local')
            def run(denoise,**kw):
                return node.MiniMaxH3FaceRefine().run(model,clip,vae,FakeVideo(source),5,12,120,.1,2.2,1,False,denoise,2,'euler','simple',42,1.,0,'Test',**kw)
            with patch.dict(sys.modules,{'ultralytics':ultralytics}),patch.object(detector,'ensure_detector',return_value=weights),patch.object(video_io,'native_video',side_effect=FakeVideo),patch.object(samplers,'CFGGuider',RecordingGuider):
                run(.25);n=calls['encode'];self.assertGreater(n,0);self.assertEqual(calls['sample'],1)
                shutil.rmtree(d/'temp')
                run(.30);self.assertEqual(calls['encode'],n*2);self.assertEqual(calls['sample'],2);self.assertEqual(calls['decode'],2)
                self.assertFalse((d/'user'/'h3_face_refine'/'encoded_latents').exists())

if __name__=='__main__':unittest.main(verbosity=2)
