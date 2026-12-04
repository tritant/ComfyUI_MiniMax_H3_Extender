"""Bounded RGB disk storage and native VIDEO I/O. No dependency on Extender."""
from __future__ import annotations
import contextlib
from datetime import datetime
from fractions import Fraction
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import numpy as np
import torch


def ffmpeg_path():
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and Path(p).is_file():
            return str(p)
    except (ImportError, RuntimeError):
        pass
    p = shutil.which('ffmpeg')
    if p:
        return p
    raise RuntimeError('FaceRefine: FFmpeg not found; install imageio-ffmpeg.')


class FFmpegError(RuntimeError):
    pass


def run_ffmpeg(command, log, interrupt=lambda: None):
    with open(log, 'wb') as err:
        proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=err, stdin=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                interrupt()
                time.sleep(0.1)
            if proc.returncode:
                raise FFmpegError('FaceRefine: FFmpeg failed: ' + Path(log).read_text(errors='replace')[-2500:])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def source_file(video, directory):
    # Native Load Video/Extender outputs expose a local source. Preserve actual
    # trimmed/cropped VIDEO semantics by materializing those variants instead.
    trim = getattr(video, 'get_active_trim_window', lambda: (0, 0))()
    crop = getattr(video, 'get_active_crop_rect', lambda: None)()
    if not any(trim or ()) and crop is None:
        getter = getattr(video, 'get_stream_source', None)
        if getter is not None:
            source = getter()
            if isinstance(source, (str, os.PathLike)) and Path(source).is_file():
                return Path(source)
            if hasattr(source, 'read') and hasattr(source, 'seek'):
                p = Path(directory) / 'source.container'
                pos = source.tell()
                try:
                    source.seek(0)
                    with p.open('wb') as f:
                        shutil.copyfileobj(source, f, length=1 << 20)
                finally:
                    source.seek(pos)
                return p
    p = Path(directory) / 'source.mp4'
    video.save_to(str(p))
    if not p.is_file():
        raise RuntimeError('FaceRefine: VIDEO could not be materialized.')
    return p


def geometry(video, path):
    try:
        width, height = video.get_dimensions()
        fps = Fraction(video.get_frame_rate()).limit_denominator(100000)
    except (AttributeError, NotImplementedError):
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(100000)
        finally:
            cap.release()
    if min(width, height) <= 0 or fps <= 0:
        raise ValueError('FaceRefine: invalid video geometry/FPS.')
    if width % 2 or height % 2:
        raise ValueError('FaceRefine DEV requires even video dimensions for H.264 output.')
    return int(width), int(height), fps


def copy_file(source,target,interrupt):
    with open(source,'rb') as src, open(target,'wb') as dst:
        while True:
            interrupt()
            block=src.read(8<<20)
            if not block: break
            dst.write(block)


@contextlib.contextmanager
def disk_frames(ffmpeg, source, directory, width, height, interrupt, lazy=False, timers=None, raw_input=None):
    directory = Path(directory)
    original = Path(raw_input) if raw_input is not None else directory / 'source.rgb'
    corrected = directory / 'corrected.rgb'
    if raw_input is None:
        with timers.phase("Video decode") if timers else contextlib.nullcontext():
            run_ffmpeg([ffmpeg, '-nostdin', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(source),
                '-map', '0:v:0', '-fps_mode', 'passthrough', '-an', '-pix_fmt', 'rgb24', '-f', 'rawvideo', str(original)], directory/'decode.log', interrupt)
    frame_bytes = width * height * 3
    count, remainder = divmod(original.stat().st_size, frame_bytes)
    if remainder or count < 1:
        raise RuntimeError('FaceRefine: source decode returned invalid frame count/geometry.')
    shape = (count, height, width, 3)
    a = b = None
    def make_corrected():
        nonlocal b
        if b is None:
            copy_file(original,corrected,interrupt)
            b = np.memmap(corrected, mode='r+', dtype=np.uint8, shape=shape)
        return b
    try:
        a = np.memmap(original, mode='r', dtype=np.uint8, shape=shape)
        yield a, make_corrected if lazy else make_corrected(), corrected
        if b is not None: b.flush()
    finally:
        for arr in (a, b):
            if arr is not None: arr._mmap.close()


class DiskImages:
    """Only a requested slice is converted from uint8 RGB to a float tensor."""
    dtype = torch.float32
    device = torch.device('cpu')

    def __init__(self, array):
        self.array = array
        self.shape = array.shape

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.array[index], copy=True)).float().div_(255)


def encode(ffmpeg, raw, source, target, width, height, fps, log, interrupt, *, export_profile=None):
    # Encode and mux together. On incompatible audio, preserve the old fallback.
    command = [ffmpeg, '-nostdin', '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
               '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', str(raw),
               '-i', str(source), '-map', '0:v:0', '-map', '1:a?', '-c:v', 'libx264',
               '-preset', 'fast', '-crf', '17', '-pix_fmt', 'yuv420p']
    if export_profile is not None:
        # The standalone defaults remain libx264/CRF17/fast. Integrated
        # exports honor the existing Final Decode codec/CRF/preset.
        profile = export_profile
        codec = profile.get('codec', 'H.264')
        if Path(target).suffix.lower() == '.mkv':
            args = ['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrp']
        else:
            args = ['-c:v', 'libx265' if codec == 'H.265 / HEVC' else 'libx264',
                    '-preset', str(profile.get('preset','fast')), '-crf', str(profile.get('crf',17)), '-pix_fmt', 'yuv420p']
        command = command[:command.index('-c:v')] + args
    flags = ['-movflags', '+faststart'] if Path(target).suffix.lower() == '.mp4' else []
    try:
        run_ffmpeg(command + ['-c:a', 'copy', *flags, str(target)], log, interrupt)
    except FFmpegError as exc:
        print(f'[H3 FaceRefine] Direct audio copy failed, trying AAC: {exc}')
        run_ffmpeg(command + ['-c:a', 'aac', '-b:a', str((export_profile or {}).get('audio_bitrate','192k')), *flags, str(target)], log, interrupt)


def output_path(root, prefix):
    # The prefix is a filename, not a path. Avoid Windows reserved separators.
    clean = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(prefix).strip())[:100]
    folder = Path(root) / 'FaceRefine'
    folder.mkdir(parents=True, exist_ok=True)
    name = f'{clean or "H3_FaceRefine"}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.mp4'
    return folder / name


def native_video(path):
    for module in ('comfy_api.latest._input_impl.video_types', 'comfy_api.latest.input_impl.video_types', 'comfy_api.input_impl'):
        try:
            return getattr(importlib.import_module(module), 'VideoFromFile')(str(path))
        except (ImportError, AttributeError):
            pass
    raise RuntimeError('FaceRefine requires native ComfyUI VIDEO support.')
