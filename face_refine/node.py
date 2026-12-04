"""One public node; the atlas engine is kept private for future reuse."""
from __future__ import annotations
import logging
import gc
import time
from pathlib import Path
import tempfile
from contextlib import contextmanager
from collections import defaultdict
import torch
import folder_paths
import comfy.model_management as mm
import comfy.samplers
import comfy.sample
import comfy.utils
from . import video_io

LOG = logging.getLogger('H3 FaceRefine')
# Production policy: keep full atlas resolution and the validated encoder mode.
VAE_TILE_BATCH = 2
VAE_TRIM_PADDING = True
VAE_REUSE_IDENTICAL_BLOCKS = True
# Crop side = face height x crop_factor; the planner sizes each dedicated atlas.
DEFAULT_CROP_FACTOR = 2.2
DEFAULT_PROMPT = ('Live-action video restoration of a single person in a face crop. '
    'Preserve the person’s identity, appearance, age, hair, pose, eye direction, '
    'expressions, lip movement, lighting, camera motion and original background. '
    'Recover natural facial anatomy, eyes, mouth and realistic skin detail. '
    'Maintain consistent identity and motion throughout the sequence.')


def _cleanup_aimdo():
    """Mirror the proven Extender clip-boundary cleanup, only after completed jobs."""
    try:
        import comfy.memory_management as memory_management
        if not getattr(memory_management, 'aimdo_enabled', False):
            return
    except ImportError:
        return
    try:
        import comfy.model_prefetch as model_prefetch
        model_prefetch.cleanup_prefetch_queues()
    except Exception as exc:
        LOG.warning('FaceRefine prefetch cleanup skipped: %s', exc)
    try:
        mm.reset_cast_buffers()
    except Exception as exc:
        LOG.warning('FaceRefine cast-buffer cleanup skipped: %s', exc)
    try:
        import comfy_aimdo.model_vbar as model_vbar
        model_vbar.vbars_reset_watermark_limits()
    except Exception as exc:
        LOG.warning('FaceRefine watermark cleanup skipped: %s', exc)


class _Noise:
    def __init__(self, seed):
        self.seed = int(seed)
    def generate_noise(self, latent):
        return comfy.sample.prepare_noise(latent['samples'], self.seed, latent.get('batch_index'))


class PhaseTimes:
    def __init__(self):
        self.values = defaultdict(float)
        self.started = time.perf_counter()

    @contextmanager
    def phase(self, name, job=None):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.values[name] += elapsed
            if job is not None:
                LOG.info('FaceRefine: job %d %s %.2fs (wall time)', job, name, elapsed)

    def report(self):
        LOG.info('FaceRefine performance (wall time; GPU work may overlap phase boundaries): %s; Total %.2fs',
                 '; '.join(f'{name} {value:.2f}s' for name, value in self.values.items()),
                 time.perf_counter()-self.started)


def _encode_atlas(vae, atlas, transform):
    # Match the original H3InjectVideoLatent cast, without a throwaway video tensor.
    from .atlas_engine import _h3_video_latent_frames
    size = int(transform['canvas'][0]); frames = int(transform['frames'])
    v = vae.encode(atlas[..., :3])
    if v.ndim == 4:
        v = v.unsqueeze(0).movedim(1, 2)
    expected = (1, 24, _h3_video_latent_frames(frames), size//16, size//16)
    if tuple(v.shape) != expected:
        raise RuntimeError(f'FaceRefine: invalid encoded atlas shape {tuple(v.shape)}, expected {expected}')
    return v.detach().to(device='cpu', dtype=torch.float32)


def _sampling_setup(patched, steps, sampler_name, scheduler, denoise, sigmas):
    sampler = comfy.samplers.sampler_object(str(sampler_name))
    if sigmas is None:
        total_steps = max(int(steps), int(steps/denoise))
        schedule = comfy.samplers.calculate_sigmas(patched.get_model_object('model_sampling'), str(scheduler), total_steps).cpu()[-(steps+1):]
    else:
        schedule = sigmas.detach().cpu().float()
    if schedule.ndim != 1 or schedule.numel() < 2 or not torch.isfinite(schedule).all() or bool((schedule[1:] > schedule[:-1]).any()) or bool((schedule < 0).any()) or float(schedule[-1]) != 0.0:
        raise ValueError('FaceRefine: SIGMAS must be a finite descending non-negative 1D schedule ending at zero.')
    return sampler, schedule


def _sample_latent(patched, conditioning, encoded, transform, history, seed,
                   setup, min_height, max_height):
    from .atlas_engine import H3AcceleratedMultiFaceDenoise, H3ProgressiveLatentSampler, _h3_video_latent_frames
    import comfy.nested_tensor
    frames = int(transform['frames'])
    dev = mm.intermediate_device()
    v = encoded.to(dev)
    a = torch.zeros((1, 32, 2, round(frames/24*40)), device=dev)
    latent = {'samples': comfy.nested_tensor.NestedTensor((v,a))}
    low = float(min(30, max_height-1))
    if low < min_height:
        low = float(min_height)
    latent, _ = H3AcceleratedMultiFaceDenoise.build_mask(
        latent, transform, 1.0, 0.35, low, float(max_height), 1.0, 9)
    guider = comfy.samplers.CFGGuider(patched)
    guider.inner_set_conds({'positive': conditioning})
    sampler, schedule = setup
    chain = transform['chain_id']
    previous, last_window = history.get(chain, (None, -2))
    local_history = {}
    if previous is not None and last_window+1 == transform['window_index']:
        local_history[chain] = previous
    else:
        transform = dict(transform, handoff_context_frames=0)
    sampled, _ = H3ProgressiveLatentSampler().run(
        [_Noise(seed)], [guider], [sampler], [schedule], [latent], [transform],
        previous_by_chain=local_history, keep_tail=_h3_video_latent_frames(transform.get('handoff_keep_frames', 5)))
    history[chain] = (local_history[chain], transform['window_index'])
    return list(sampled[0]['samples'].unbind())[0].detach().cpu()


def _decode_atlas(vae, video_latent, transform):
    size = int(transform['canvas'][0]); frames = int(transform['frames'])
    decoded = vae.decode(video_latent.to(mm.intermediate_device()))
    if decoded.ndim == 5:
        decoded = decoded.reshape(-1, *decoded.shape[-3:])
    if decoded.ndim != 4 or tuple(decoded.shape[:3]) != (frames, size, size) or decoded.shape[-1] < 3:
        raise RuntimeError(f'FaceRefine: invalid decoded atlas shape {tuple(decoded.shape)}; expected {frames} x {size} x {size} x RGB.')
    return decoded[..., :3].detach().cpu()


def _sample_atlas(patched, vae, conditioning, atlas, transform, history, seed,
                  steps, sampler_name, scheduler, denoise, min_height, max_height, sigmas=None):
    # Small reference entry point used by tests.
    encoded = _encode_atlas(vae, atlas, transform)
    sampled = _sample_latent(patched, conditioning, encoded, transform, history, seed,
                            _sampling_setup(patched, steps, sampler_name, scheduler, denoise, sigmas), min_height, max_height)
    return _decode_atlas(vae, sampled, transform)


def merge_atlas(original, corrected, atlas, transform, blend, colour_match):
    from .roi import merge_atlas_roi
    return merge_atlas_roi(original, corrected, atlas, transform, blend, colour_match)


def _validate(min_face_height, max_face_height, window_seconds, fps):
    if min_face_height >= max_face_height:
        raise ValueError('FaceRefine: min_face_height must be lower than max_face_height.')
    if int(window_seconds*float(fps)) < 22:
        raise ValueError('FaceRefine: window_seconds too short for H3 temporal context.')


class MiniMaxH3FaceRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL',), 'clip': ('CLIP',), 'vae': ('VAE',), 'video': ('VIDEO',),
            'max_faces': ('INT', {'default':10,'min':1,'max':32,'step':1,'tooltip':'Maximum selected tracks per shot.'}),
            'min_face_height': ('INT', {'default':12,'min':4,'max':256,'step':1}),
            'max_face_height': ('INT', {'default':180,'min':8,'max':1024,'step':1,'tooltip':'Strict cutoff in source pixels; close faces are not pasted.'}),
            'confidence': ('FLOAT', {'default':0.20,'min':0.05,'max':0.95,'step':0.05}),
            'crop_factor': ('FLOAT', {'default':2.2,'min':1.2,'max':3.0,'step':0.05,'tooltip':'Crop size relative to detected face height. Higher values keep more surrounding context; lower values crop tighter.'}),
            'window_seconds': ('FLOAT', {'default':4.0,'min':1.0,'max':15.0,'step':0.25}),
            'detect_cuts': ('BOOLEAN', {'default':True}),
            'denoise': ('FLOAT', {'default':0.25,'min':0.05,'max':1.0,'step':0.05}),
            'steps': ('INT', {'default':2,'min':1,'max':100,'step':1}),
            'sampler_name': (comfy.samplers.KSampler.SAMPLERS, {'default':'euler'}),
            'scheduler': (comfy.samplers.KSampler.SCHEDULERS, {'default':'simple'}),
            'seed': ('INT', {'default':42,'min':0,'max':0xffffffffffffffff}),
            'blend': ('FLOAT', {'default':1.0,'min':0.0,'max':1.0,'step':0.05}),
            'colour_match': ('FLOAT', {'default':1.0,'min':0.0,'max':1.0,'step':0.05}),
            'filename_prefix': ('STRING', {'default':'H3_FaceRefine'}),
        }, 'optional': {
            'sigmas': ('SIGMAS', {'tooltip':'Optional exact sigma sequence; overrides denoise/steps/scheduler.'}),
        }}

    RETURN_TYPES = ('VIDEO',)
    RETURN_NAMES = ('video',)
    FUNCTION = 'run'
    CATEGORY = 'MiniMax H3/Face Refine'
    OUTPUT_NODE = True
    DESCRIPTION = 'Repair multiple distant faces in an existing video with H3 atlas refinement. Only face regions are regenerated; original audio is remuxed when compatible.'

    @torch.inference_mode()
    def run(self, model, clip, vae, video, max_faces, min_face_height,
            max_face_height, confidence, crop_factor, window_seconds, detect_cuts,
            denoise, steps, sampler_name, scheduler, seed, blend, colour_match, filename_prefix, sigmas=None, *, output_override=None, export_profile=None, raw_input=None, encode_callback=None, debug_path=None):
        try:
            from ultralytics import YOLO
            from .detector import ensure_detector, scan
            from .planner import AtlasPlanner
            from .atlas_engine import H3AcceleratedMultiFaceDenoise
        except ImportError as exc:
            raise RuntimeError('FaceRefine: install requirements.txt with ComfyUI Python before running.') from exc
        if detect_cuts:
            try:
                import scenedetect
            except ImportError as exc:
                raise RuntimeError('FaceRefine: install scenedetect or disable detect_cuts.') from exc
        interrupt = mm.throw_exception_if_processing_interrupted
        output = (Path(output_override) if output_override is not None else
                  video_io.output_path(folder_paths.get_output_directory(), filename_prefix))
        ffmpeg = video_io.ffmpeg_path()
        scratch = Path(folder_paths.get_temp_directory()) / 'h3_face_refine'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='run_', dir=scratch) as work:
            work = Path(work)
            source = video_io.source_file(video, work)
            width,height,fps = video_io.geometry(video, source)
            _validate(min_face_height,max_face_height,window_seconds,fps)
            if abs(float(fps)-24)>0.01:
                LOG.warning('FaceRefine: H3 is trained at 24 FPS; source FPS %s will be preserved, motion may differ.',fps)
            LOG.info('FaceRefine: source %dx%d, %s FPS; automatic single-face atlas resolution',width,height,fps)
            job_count = 0
            timers = PhaseTimes()
            # Exact no-op: do not even decode an MP4 if blending is disabled.
            if raw_input is None and encode_callback is None and blend == 0 and source.suffix.lower() == output.suffix.lower() and output.suffix.lower() in ('.mp4', '.mkv'):
                staging = output.with_name('.'+output.stem+'.partial'+output.suffix)
                try:
                    with timers.phase('Video copy (blend=0)'):
                        video_io.copy_file(source,staging,interrupt)
                    if tuple(video_io.native_video(staging).get_dimensions()) != (width,height):
                        raise RuntimeError('FaceRefine: output dimensions differ from input.')
                    interrupt()
                    staging.replace(output)
                finally:
                    staging.unlink(missing_ok=True)
                timers.report()
                return {'ui': {'h3_face_refine_video':[{'filename':output.name,'subfolder':'FaceRefine','type':'output'}]}, 'result':(video_io.native_video(output),)}
            with video_io.disk_frames(ffmpeg,source,work,width,height,interrupt,lazy=True,timers=timers,raw_input=raw_input) as (original,make_corrected,raw):
                corrected = None
                jobs_on_disk = []
                if blend > 0:
                    from . import detection_cache
                    detector_path = ensure_detector(folder_paths,interrupt)
                    device = mm.get_torch_device()
                    use_cuda = device.type == 'cuda' and torch.cuda.is_available()
                    detection_device = str(device) if use_cuda else 'cpu'
                    detection_batch = 8 if use_cuda else 1
                    with timers.phase('Detection/cache'):
                        key = detection_cache.key_for(raw_input if raw_input is not None else source, detector_path, confidence, fps, detect_cuts, detection_device, (width,height,len(original)), interrupt)
                        cache_dir = detection_cache.persistent_directory(folder_paths)
                        cached = detection_cache.load(cache_dir,key,len(original))
                        if cached is None:
                            LOG.info('FaceRefine: detecting %d frames on %s (batch=%d, imgsz=1280)',len(original),detection_device,detection_batch)
                            if use_cuda:
                                mm.unload_all_models()
                                mm.soft_empty_cache()
                            detector = None
                            try:
                                detector = YOLO(str(detector_path))
                                progress = comfy.utils.ProgressBar(len(original))
                                cached = scan(original,detector,confidence,0,float('inf'),float(fps),detect_cuts,interrupt,progress,device=detection_device,batch_size=detection_batch)
                            finally:
                                del detector
                                if use_cuda:
                                    gc.collect()
                                    mm.soft_empty_cache()
                            detection_cache.save(cache_dir,key,cached)
                        else:
                            LOG.info('FaceRefine: detection cache hit; YOLO skipped')
                        boxes,confs,segments = detection_cache.filter_size(cached,min_face_height,max_face_height)
                    debug_boxes = {} if debug_path is not None else None
                    LOG.info('FaceRefine: %d frames, %d shots, %d eligible detections',len(original),len(segments),sum(map(len,boxes)))
                    LOG.info('FaceRefine: VAE encode/decode use native ComfyUI; device=%s dtype=%s; watch for native tiled fallback warnings between atlas start and timing logs',getattr(vae,'device','unknown'),getattr(vae,'vae_dtype','unknown'))
                    LOG.info("FaceRefine: each face uses only its detected time span; split only beyond the existing 362-frame limit")
                    from . import vae_accel
                    encoder = vae_accel.EncoderSession(vae, VAE_TILE_BATCH, VAE_TRIM_PADDING,
                                                       VAE_REUSE_IDENTICAL_BLOCKS, interrupt)
                    # Phase 1: encode each atlas once; retain only its latent and transform.
                    for shot_start,shot_end in segments:
                        interrupt()
                        if not any(boxes[shot_start:shot_end]):
                            continue
                        pick = {'frames':shot_end-shot_start, 'boxes':boxes[shot_start:shot_end], 'confs':confs[shot_start:shot_end], 'segments':[(0,shot_end-shot_start)]}
                        debug_selected = None
                        if debug_boxes is not None:
                            def debug_selected(i, number, box, offset=shot_start):
                                debug_boxes.setdefault(offset+i, []).append((number, tuple(map(float, box))))
                        jobs = AtlasPlanner().iter_jobs(video_io.DiskImages(original[shot_start:shot_end]),pick,float(fps),None,confidence,max_faces,window_seconds,0.2,float(crop_factor),min_face_height,0.25,False,max_face_height,5,17,31,debug_selected=debug_selected)
                        try:
                            while True:
                                with timers.phase('Tracking/atlas preparation'):
                                    item = next(jobs,None)
                                if item is None:
                                    break
                                atlas,transform = item
                                del item
                                interrupt()
                                job_count += 1
                                LOG.info('FaceRefine: VAE encode Face %d - Window %d/%d, shot %d, %dx%d (cell %d), %d source frames / %d padded frames',int(transform.get('face_index', job_count)),int(transform.get('window_number', transform.get('window_index', 0)+1)),int(transform.get('window_total', 1)),shot_start,*transform['canvas'],transform['atlas_cell'],transform['valid_frames'],transform['frames'])
                                with timers.phase('VAE encode', job_count):
                                    with encoder.patch():
                                        encoded = _encode_atlas(vae,atlas,transform)
                                del atlas
                                latent_path = work/f'atlas_{job_count:06d}.pt'
                                with timers.phase('Latent disk I/O'):
                                    torch.save(encoded,latent_path)
                                del encoded
                                jobs_on_disk.append((shot_start,shot_end,transform,latent_path))
                        finally:
                            jobs.close()
                    encoder.finish()
                    del encoder
                    if debug_boxes is not None:
                        try:
                            from .debug_preview import write_preview
                            write_preview(ffmpeg, original, cached[0], debug_boxes, fps, debug_path, work / 'debug.log', interrupt)
                        except Exception as exc:
                            # Diagnostics must not prevent normal restoration.
                            if any(c.__name__ == 'InterruptProcessingException' for c in type(exc).__mro__):
                                raise
                            LOG.warning('FaceRefine: debug preview unavailable: %s', exc)
                    if job_count:
                        # Phase 2: one model patch, one schedule; preserve job order and handoff.
                        with timers.phase('H3 conditioning/setup'):
                            conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(DEFAULT_PROMPT,minimax_ref_items=[]))
                            patched_model, _ = H3AcceleratedMultiFaceDenoise.prepare_model(model)
                            setup = _sampling_setup(patched_model,steps,sampler_name,scheduler,denoise,sigmas)
                        history = {}; previous_shot = None
                        for index,(shot_start,shot_end,transform,latent_path) in enumerate(jobs_on_disk,1):
                            interrupt()
                            if shot_start != previous_shot:
                                history.clear(); previous_shot = shot_start
                            LOG.info('FaceRefine: H3 sample Face %d - Window %d/%d (%d/%d jobs), %dx%d, %d frames',int(transform.get('face_index', index)),int(transform.get('window_number', transform.get('window_index', 0)+1)),int(transform.get('window_total', 1)),index,job_count,*transform['canvas'],transform['frames'])
                            with timers.phase('Latent disk I/O'):
                                encoded = torch.load(latent_path,map_location='cpu',weights_only=True)
                            with timers.phase('H3 sampling', index):
                                sampled = _sample_latent(patched_model,conditioning,encoded,transform,history,seed,setup,min_face_height,max_face_height)
                            del encoded
                            with timers.phase('Latent disk I/O'):
                                torch.save(sampled,latent_path)
                            del sampled
                            with timers.phase('AIMDO cleanup'):
                                _cleanup_aimdo()
                        history.clear()
                        # Keep patched_model alive through decoding (ComfyUI weak references).
                        del conditioning,setup
                        with timers.phase('RGB cache copy'):
                            corrected = make_corrected()
                        # Phase 3: decode once, immediately composite and discard each atlas.
                        for index,(shot_start,shot_end,transform,latent_path) in enumerate(jobs_on_disk,1):
                            interrupt()
                            LOG.info('FaceRefine: VAE decode/merge Face %d - Window %d/%d (%d/%d jobs), %dx%d, %d frames',int(transform.get('face_index', index)),int(transform.get('window_number', transform.get('window_index', 0)+1)),int(transform.get('window_total', 1)),index,job_count,*transform['canvas'],transform['frames'])
                            with timers.phase('Latent disk I/O'):
                                sampled = torch.load(latent_path,map_location='cpu',weights_only=True)
                                latent_path.unlink()
                            with timers.phase('VAE decode', index):
                                refined = _decode_atlas(vae,sampled,transform)
                            del sampled
                            with timers.phase('Face compositing', index):
                                merge_atlas(original[shot_start:shot_end],corrected[shot_start:shot_end],refined,transform,blend,colour_match)
                            del refined
                        del patched_model
                if corrected is not None:
                    corrected.flush()
                staging = output.with_name('.'+output.stem+'.partial'+output.suffix)
                try:
                    interrupt()
                    with timers.phase('Video export'):
                        if raw_input is None and encode_callback is None and not job_count and source.suffix.lower()==output.suffix.lower() and output.suffix.lower() in ('.mp4', '.mkv'):
                            video_io.copy_file(source,staging,interrupt)
                        else:
                            input_rgb = raw if corrected is not None else (raw_input if raw_input is not None else work/'source.rgb')
                            if encode_callback is not None:
                                encode_callback(ffmpeg,input_rgb,source,staging,width,height,fps,work/'encode.log',interrupt,
                                                export_profile=export_profile, unchanged=not job_count, fresh_rgb=raw_input is not None)
                            else:
                                video_io.encode(ffmpeg,input_rgb,source,staging,width,height,fps,work/'encode.log',interrupt,export_profile=export_profile)
                    interrupt()
                    result_video = video_io.native_video(staging)
                    if tuple(result_video.get_dimensions()) != (width,height):
                        raise RuntimeError('FaceRefine: output dimensions differ from input.')
                    del result_video
                    staging.replace(output)
                finally:
                    staging.unlink(missing_ok=True)
            timers.report()
        result_video = video_io.native_video(output)
        LOG.info('FaceRefine: finished %d temporal jobs: %s',job_count,output)
        return {'ui': {'h3_face_refine_video':[{'filename':output.name,'subfolder':'FaceRefine','type':'output'}]}, 'result':(result_video,)}
