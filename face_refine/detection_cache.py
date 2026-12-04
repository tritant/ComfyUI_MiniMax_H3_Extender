"""Bounded, content-addressed detection cache. Only JSON, never executable data."""
import hashlib
import json
from pathlib import Path
import os
import tempfile
from importlib.metadata import version, PackageNotFoundError
import math


def _hash(path, interrupt):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        while True:
            interrupt()
            b = f.read(8<<20)
            if not b: break
            h.update(b)
    return h.hexdigest()


def persistent_directory(folder_paths):
    """Keep the bounded cache outside ComfyUI's startup-cleaned temp tree."""
    get_user_directory = getattr(folder_paths, 'get_user_directory', None)
    if callable(get_user_directory):
        return Path(get_user_directory()) / 'h3_face_refine' / 'detection_cache'
    return Path(folder_paths.models_dir) / 'h3_face_refine_cache' / 'detection_cache'


def key_for(source, detector, confidence, fps, cuts, device, geometry, interrupt):
    versions = {}
    for name in ('ultralytics','scenedetect','opencv-python','torch','imageio-ffmpeg'):
        try: versions[name] = version(name)
        except PackageNotFoundError: versions[name] = None
    key = [1,_hash(source,interrupt),_hash(detector,interrupt),float(confidence),str(fps),bool(cuts),device,geometry,1280,8 if device.startswith('cuda') else 1,versions]
    return hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()


def load(directory,key,count):
    p=Path(directory)/(key+'.json')
    try:
        if p.stat().st_size>64<<20: return None
        boxes,confs,segments=json.loads(p.read_text(encoding='utf-8'))
        if len(boxes)!=count or len(confs)!=count or not segments: return None
        if any(len(b)!=len(c) for b,c in zip(boxes,confs)): return None
        if any(len(box)!=4 or not all(math.isfinite(x) for x in box) or box[2]<=box[0] or box[3]<=box[1] for frame in boxes for box in frame): return None
        if any(not math.isfinite(c) or not 0<=c<=1 for frame in confs for c in frame): return None
        if segments[0][0]!=0 or segments[-1][1]!=count or any(not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=count for a,b in segments) or any(a[1]!=b[0] for a,b in zip(segments,segments[1:])): return None
        try: os.utime(p,None)
        except OSError: pass
        return boxes,confs,segments
    except (OSError,ValueError,TypeError,IndexError): return None


def save(directory,key,value):
    directory=Path(directory)
    tmp=None
    try:
        directory.mkdir(parents=True,exist_ok=True)
        data=json.dumps(value,separators=(',',':'),allow_nan=False)
        if len(data)>64<<20: return
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=directory,suffix='.part',delete=False) as f:
            tmp=Path(f.name); f.write(data)
        tmp.replace(directory/(key+'.json'))
        files=sorted(directory.glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        total=0
        for i,p in enumerate(files):
            total+=p.stat().st_size
            if i>=16 or total>128<<20: p.unlink(missing_ok=True)
    except (OSError,ValueError): pass
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)


def filter_size(value,minimum,maximum):
    boxes,confs,segments=value
    b,c=[],[]
    for frame,scores in zip(boxes,confs):
        keep=[(box,score) for box,score in zip(frame,scores) if minimum<=box[3]-box[1]<maximum]
        b.append([x[0] for x in keep]); c.append([x[1] for x in keep])
    return b,c,segments
