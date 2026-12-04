"""Final-only RGB capture and delivery. Never changes the generation cache.

Fresh exact sidecars may have a matching temporary pre-compression RGB file.
Old projects fall back to their video sidecars; no extra VAE decode is allowed.
"""
from contextvars import ContextVar
from contextlib import contextmanager
import functools
import hashlib
import inspect
import logging
import os
from pathlib import Path
import shutil
import uuid

LOG = logging.getLogger(__name__)
_CAPTURE = ContextVar('h3_face_rgb_capture', default=False)
MAX_RGB_BYTES = 32 * 1024**3

@contextmanager
def capture_scope(enabled):
    token = _CAPTURE.set(bool(enabled))
    try:
        yield
    finally:
        _CAPTURE.reset(token)


def prompt_face_consumers(prompt, owner):
    consumers = set()
    if not isinstance(prompt, dict) or owner is None:
        return consumers
    nodes = {str(k): v for k,v in prompt.items()}
    for final_id, node in nodes.items():
        if not isinstance(node, dict) or node.get('class_type') != 'MiniMaxH3MotionContextDiskFinalDecode':
            continue
        inputs = node.get('inputs') or {}
        enabled = inputs.get('face_refine_enabled')
        if enabled is not True and not isinstance(enabled, (list, tuple)):
            continue
        link = inputs.get('cache'); seen = set()
        while isinstance(link, (tuple,list)) and len(link) >= 2 and link[1] == 0:
            key = str(link[0])
            if key == str(owner):
                consumers.add(final_id)
                break
            if key in seen:
                break
            seen.add(key)
            upstream = nodes.get(key, {})
            if not isinstance(upstream, dict):
                break
            if upstream.get('class_type') != 'MiniMaxH3MotionContextDiskJoin':
                break
            link = (upstream.get('inputs') or {}).get('previous_cache')
    return consumers


def prompt_requests_capture(prompt, owner):
    return bool(prompt_face_consumers(prompt, owner))


def capture_final_decode(fn):
    sig = inspect.signature(fn)
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        cache = bound.arguments.get("cache")
        try:
            with capture_scope(bound.arguments.get('face_refine_enabled', False)):
                return fn(*args, **kwargs)
        finally:
            release = getattr(cache, "release_face_refine_runtime", None)
            if release is not None:
                release(bound.arguments.get("unique_id"))
    return wrapped


def _rgb_path(segment):
    from . import motion_context_disk as d
    p = Path(segment)
    st = p.stat()
    key = hashlib.sha256(repr((str(p.resolve()), st.st_size, st.st_mtime_ns, st.st_ino)).encode()).hexdigest()
    return d._preview_temp_root() / 'h3_face_rgb' / (key + '.rgb')


def capture_rgb(segment, video, fps, adjustment):
    if not _CAPTURE.get():
        return
    from . import motion_context_disk as d
    from .face_refine.video_io import run_ffmpeg
    # Match the existing segment encoder: finish writing this optional capture
    # at a clip boundary, without consuming ComfyUI's interrupt flag.
    interrupt = lambda: None
    path = None; staged = None; neutral = None
    try:
        path = _rgb_path(segment)
        path.parent.mkdir(parents=True, exist_ok=True)
        n,h,w = map(int,video.shape[:3]); size = n*h*w*3
        if size > MAX_RGB_BYTES:
            return
        require_scratch_space(path.parent, 2*size)
        # Bounded scratch storage, independent of all .h3cache data.
        existing = sorted(path.parent.glob('*.rgb'), key=lambda p:p.stat().st_mtime_ns)
        total = sum(p.stat().st_size for p in existing)
        for p in existing:
            if total + size <= MAX_RGB_BYTES: break
            length = p.stat().st_size
            p.unlink(missing_ok=True); total -= length
        staged = path.with_suffix('.'+uuid.uuid4().hex+'.part')
        neutral = staged.with_suffix('.input')
        with neutral.open('wb') as f:
            # Reuse the exact same RGB quantization as the original encoder.
            class Sink: pass
            sink = Sink(); sink.stdin = f
            d._write_image_frames(sink, video)
        adjustment = d._normalize_color_adjustment(adjustment)
        if d._color_is_neutral(adjustment):
            os.replace(neutral, staged)
        else:
            vf = d._ffmpeg_color_filter([{'index':0,'start':0.,'end':(n+1)/float(fps),'adjustment':adjustment,'modified':True}])
            run_ffmpeg([d._find_ffmpeg(),'-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i',str(neutral),'-vf',vf,'-pix_fmt','rgb24','-f','rawvideo',str(staged)], staged.with_suffix('.log'), interrupt)
        if staged.stat().st_size != size:
            raise ValueError('unexpected RGB size')
        os.replace(staged,path)
        LOG.info('FaceRefine: retained %d pre-compression RGB frames for %s',n,Path(segment).name)
    except Exception as exc:
        # An optional scratch capture must never invalidate a completed clip.
        LOG.warning('FaceRefine: RGB capture unavailable; using video cache: %s',exc)
    finally:
        for p in (staged,neutral,staged.with_suffix('.log') if staged else None):
            if p is not None:
                try:p.unlink(missing_ok=True)
                except OSError:pass


def timeline(data_path, manifest, fps):
    from . import motion_context_disk as d
    segments = [dict(x) for x in manifest.get('segments',[])]
    mode = str(manifest.get('sequence_mode','ref2va'))
    if mode in ('fl2va','ref2va_independent'):
        from .fl2va_engine import _timeline_segments
        segments = _timeline_segments(data_path,segments)
    prefix = d._source_frame_count(d._source_meta(manifest))
    lengths = [int(s['frames']) - (int(s.get('trim_frames',0)) if i else 0) for i,s in enumerate(segments)]
    if not lengths or any(n<=0 for n in lengths) or prefix<0:
        raise ValueError('FaceRefine: invalid final clip boundaries')
    return segments,prefix,lengths


def exact_paths(data_path, manifest, segments, profile):
    from . import motion_context_disk as d
    if str(manifest.get('sequence_mode','ref2va')) in ('fl2va','ref2va_independent'):
        from .fl2va_engine import _plan_final_video_cache_path
        return [_plan_final_video_cache_path(data_path,str(s.get('clip_id') or ''),profile) for s in segments]
    return [d._ref2va_final_segment_cache_path(data_path,i,profile) for i in range(len(segments))]


def verified_exact_paths(data_path, manifest, profile, segments, lengths):
    from . import motion_context_disk as d
    paths = exact_paths(data_path,manifest,segments,profile)
    for p,s,n in zip(paths,segments,lengths):
        kwargs = {'visible_frames':n} if str(manifest.get('sequence_mode','ref2va')) in ('fl2va','ref2va_independent') else {}
        if not d._final_segment_cache_meta_matches(s,profile,d._normalize_color_adjustment(s.get('color_adjustment')),p,**kwargs):
            return None
    return paths


def assemble_rgb(source, data_path, manifest, profile, segments, prefix, lengths, work, width, height, fps, interrupt):
    """Use retained RGB only when it belongs to a verified exact sidecar.

    If none is available, the existing finished movie is the input. Otherwise
    decode old sidecars individually, retaining the fresh RGB unchanged.
    """
    from . import motion_context_disk as d
    from .face_refine.video_io import run_ffmpeg
    frame_bytes = width*height*3
    captured = []
    try:
        paths = verified_exact_paths(data_path,manifest,profile,segments,lengths)
        if paths is None:
            return None,[]
        for p,n in zip(paths,lengths):
            candidate = _rgb_path(p)
            captured.append(candidate if candidate.is_file() and candidate.stat().st_size == n*frame_bytes else None)
    except OSError:
        return None,[]
    if not any(captured):
        return None,[]
    raw = Path(work)/'assembled.rgb'
    ffmpeg=d._find_ffmpeg()
    used=[]
    try:
        entries = ([(source,prefix,None)] if prefix else []) + list(zip(paths,lengths,captured))
        # Captures already occupy the temp volume. Account for their incremental
        # deletion instead of requiring space for three complete RGB copies.
        growth = peak = 0
        for _,n,cap in entries:
            size = n*frame_bytes
            peak = max(peak,growth+size*(2 if cap is None else 1))
            if cap is None:
                growth += size
        require_scratch_space(work,max(peak,growth+sum(n for _,n,_ in entries)*frame_bytes))
        with raw.open('wb') as out:
            for i,(video,n,cap) in enumerate(entries):
                interrupt()
                if cap is None:
                    part=Path(work)/f'decode_{i}.rgb'
                    # Decode entire cached clips and validate their actual length.
                    # Only Clip 0 is extracted from the beginning of the full movie.
                    limit = ['-frames:v',str(n)] if prefix and i == 0 else []
                    run_ffmpeg([ffmpeg,'-y','-i',str(video),'-map','0:v:0','-an',*limit,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo',str(part)],Path(work)/'rgb_decode.log',interrupt)
                else:
                    part=cap; used.append(cap)
                if part.stat().st_size != n*frame_bytes:
                    raise ValueError('RGB frame count/geometry mismatch')
                with part.open('rb') as f:
                    while True:
                        interrupt(); b=f.read(8<<20)
                        if not b:break
                        out.write(b)
                # The captured input is disposable; the exact video sidecar
                # remains the fallback if any later part fails.
                part.unlink(missing_ok=True)
        LOG.info('FaceRefine: pre-compression RGB used for %d/%d generated clips',len(used),len(lengths))
        return raw,used
    except BaseException as exc:
        raw.unlink(missing_ok=True)
        for part in Path(work).glob("decode_*.rgb"):
            part.unlink(missing_ok=True)
        if not isinstance(exc,Exception) or any(c.__name__ == 'InterruptProcessingException' for c in type(exc).__mro__):
            raise
        LOG.warning('FaceRefine: RGB assembly unavailable, using existing final video: %s',exc)
        return None,[]


class Delivery:
    """Encode each final timeline segment once; concat and mux by stream copy."""
    def __init__(self, work, prefix, lengths, profile, *, need_clips=True, original_paths=None):
        self.work=Path(work); self.prefix=prefix; self.lengths=list(lengths); self.profile=profile; self.paths=[]
        self.need_clips=bool(need_clips)
        self.original_paths=original_paths
        self.unchanged=False

    def encode(self, ffmpeg, raw, source, target, width,height,fps,log,interrupt, *, unchanged=False, fresh_rgb=False, segments_only=False, **kwargs):
        from . import motion_context_disk as d
        from .face_refine.video_io import run_ffmpeg, copy_file, FFmpegError
        sizes=([self.prefix] if self.prefix else [])+self.lengths
        if self.need_clips and Path(raw).stat().st_size != sum(sizes)*width*height*3:
            raise ValueError('FaceRefine: corrected frame count does not match clip boundaries')
        # For an unchanged cached Full Batch, the existing video sidecars are
        # already precisely the segments of the finished movie. Reuse them.
        if unchanged:
            copy_file(source,target,interrupt)
            self.paths=list(self.original_paths or [])
            self.unchanged = True
            return
        profile=d.normalize_full_batch_export_profile(self.profile)
        if profile['codec']=='H.264':ffmpeg=d._preferred_h264_ffmpeg(ffmpeg)
        extension=d._full_batch_export_profile_extension(profile)
        args=d._video_reencode_args(ffmpeg,profile['codec'],profile['crf'],profile['preset'])
        flags=['-movflags','+faststart'] if Path(target).suffix.lower()=='.mp4' else []
        raw_args=['-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps)]
        def encode_once(encoder_args):
            if not self.need_clips:
                # No reason to split when only the assembled export is requested.
                run_ffmpeg([ffmpeg,'-y',*raw_args,'-i',str(raw),'-i',str(source),'-map','0:v:0','-map','1:a?',*encoder_args,'-c:a','copy',*flags,str(target)],log,interrupt)
                return []
            # Independent encoder instances produce closed, independently
            # decodable streams at every logical clip boundary. No seek or GOP cut.
            offset=0; paths=[]
            for i,n in enumerate(sizes):
                interrupt()
                p=self.work/f'face_segment_{i:04d}.{extension}'
                run_ffmpeg([ffmpeg,'-y',*raw_args,'-skip_initial_bytes',str(offset*width*height*3),'-i',str(raw),'-frames:v',str(n),'-an',*encoder_args,str(p)],log,interrupt)
                paths.append(p);offset+=n
            if segments_only:
                return paths[1:] if self.prefix else paths
            joined=self.work/f'face_joined.{extension}'
            d._concat_video_stream_copy(ffmpeg,paths,joined,self.work/'face_concat.log')
            run_ffmpeg([ffmpeg,'-y','-i',str(joined),'-i',str(source),'-map','0:v:0','-map','1:a?','-c','copy',*flags,str(target)],log,interrupt)
            return paths[1:] if self.prefix else paths
        try:
            self.paths=encode_once(args)
        except FFmpegError:
            if 'h264_nvenc' not in args:raise
            # Never mix NVENC and libx264 segments inside a single concatenation.
            LOG.warning('FaceRefine: NVENC unavailable during export; retrying all segments with libx264')
            self.paths=encode_once(d._video_reencode_args(ffmpeg,'H.264 CPU (libx264)',profile['crf'],profile['preset']))

    def export_clips(self, data_path, manifest, segments, source, fps, audio_bitrate, workflow,prompt, save,editor, sync_mode):
        from . import motion_context_disk as d
        if not (save or editor):return {}
        if len(self.paths)!=len(segments):raise ValueError('FaceRefine: corrected clip set incomplete')
        ffmpeg=d._find_ffmpeg(); token='face_'+uuid.uuid4().hex
        audio=[self.work/f'clip_{i:04d}.f32le' for i in range(len(segments))]
        sr,ch,_=d._write_preview_pcm_audio(ffmpeg,data_path,segments,len(segments),float(fps),self.work/'audio.f32le',token,individual_raw_audio_paths=audio,source_meta=d._source_meta(manifest))
        directory,clips,wavs=d._export_individual_final_clips_from_pcm(ffmpeg,self.paths,audio,source,self.profile,audio_bitrate,sr,ch,token,workflow=workflow,prompt=prompt,save_wav=editor,editor_temporary=editor and not save)
        info={'individual_clips_dir':str(directory),'individual_clips_count':len(clips)} if save else {}
        if editor:
            batch=d._video_editor_batch_payload(data_path=data_path,manifest=manifest,segment_paths=self.paths,segments=segments,clip_paths=clips,wav_paths=wavs,fps=float(fps),export_profile=self.profile,sync_mode=sync_mode)
            if not save:batch['editor_temp_dir']=str(directory.resolve())
            info['video_editor_batch']=batch
        return info


def require_scratch_space(directory, required):
    free = shutil.disk_usage(directory).free
    if free < required:
        raise OSError(f'FaceRefine: insufficient temporary disk space ({free / 2**30:.1f} GiB free, {required / 2**30:.1f} GiB needed)')


def decode_source_rgb(source, work, width, height, interrupt):
    from . import motion_context_disk as d
    from .face_refine.video_io import run_ffmpeg
    raw = Path(work)/'source_decoded.rgb'
    run_ffmpeg([d._find_ffmpeg(),'-y','-i',str(source),'-map','0:v:0','-an',
                '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo',str(raw)],
               Path(work)/'source_decode.log',interrupt)
    frames, remainder = divmod(raw.stat().st_size,width*height*3)
    if remainder or not frames:
        raise ValueError('FaceRefine: invalid decoded source geometry')
    return raw, frames


def export_original_clips(source, data_path, fps, profile, source_profile, delivery, workflow, prompt,
                          sync_mode, audio_bitrate, *, allow_decode=True):
    """Restore deferred native delivery, never touch latents or the final movie."""
    import tempfile
    from . import motion_context_disk as d
    from .face_refine.video_io import geometry
    if not (delivery.get('save') or delivery.get('editor')):
        return {}
    data_path = Path(data_path)
    manifest = d._load_manifest_from_paths(data_path,data_path.with_suffix('.json')) or {}
    segments,prefix,lengths = timeline(data_path,manifest,fps)
    source_profile = d.normalize_full_batch_export_profile(source_profile)
    profile = d.normalize_full_batch_export_profile(profile)
    paths = verified_exact_paths(data_path,manifest,source_profile,segments,lengths)
    with tempfile.TemporaryDirectory(prefix='h3_face_native_',dir=d._preview_temp_root()) as tmp:
        # Exact sidecars are the same inputs the historical exporter uses.
        if paths is not None:
            engine = Delivery(tmp,prefix,lengths,source_profile,original_paths=paths)
            engine.paths = paths
        else:
            if not allow_decode:
                raise RuntimeError('FaceRefine: native sidecars unavailable after interruption; no further video encoding performed')
            from comfy.model_management import throw_exception_if_processing_interrupted as interrupt
            width,height,actual_fps = geometry(d._video_output_from_path(source),source)
            require_scratch_space(tmp, (prefix+sum(lengths))*width*height*3)
            raw,count = decode_source_rgb(source,tmp,width,height,interrupt)
            if count != prefix+sum(lengths):
                raise ValueError('FaceRefine: cannot export original clips: actual frame count differs from timeline')
            LOG.warning('FaceRefine: exact sidecars missing; extracting original clips without VAE from the finished movie')
            engine = Delivery(tmp,prefix,lengths,profile)
            # Encode only the requested segments; no joined video or mux is needed.
            engine.encode(d._find_ffmpeg(),raw,source,Path(tmp)/('native'+Path(source).suffix),width,height,actual_fps,Path(tmp)/'native.log',interrupt,segments_only=True)
        return engine.export_clips(data_path,manifest,segments,source,fps,audio_bitrate,workflow,prompt,
                                   delivery.get('save'),delivery.get('editor'),sync_mode)
