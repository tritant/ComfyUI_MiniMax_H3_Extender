"""
MiniMax H3 Extender
===================

One horizontal, JS-driven sequence node that replaces the repeated
Ref2VA -> Motion Context -> Sampler -> Disk Join graph while keeping the
validated disk cache and the separate Final Decode / Preview node.

The node intentionally accepts an already-patched H3 MODEL. Sigma-shift,
upstream LoRA, Spectrum or other model patches therefore compose normally
before the Extender; optional card-local LoRAs can be stacked on top per clip.
"""

from __future__ import annotations

import asyncio
import copy
import datetime as _datetime
import hashlib
import functools
import inspect
import json
import logging
import mimetypes
import math
import os
import re
from pathlib import Path
import secrets
import shutil
import subprocess
import time
import uuid
import zipfile
from collections.abc import Mapping
import numpy as np
import torch
import torchaudio
import comfy.model_management
import comfy.sd
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview
import folder_paths
import node_helpers
from aiohttp import web
from PIL import Image, ImageEnhance, ImageOps
from server import PromptServer

from .motion_context_ram import MiniMaxH3MotionContextRAM, _streams_from_latent
from .latent_refine_engine import upscale_for_refine, preserve_first_pass_audio
from .latent_upscaler import target_dimensions
from .prompt_bridge import MAX_PROMPTS, PROMPT_PACK_TYPE, _prompt_pack_signature
from .reference_bridge import MAX_REFERENCE_SLOTS, REF_PACK_TYPE
from .motion_context_disk import (
    CACHE_VERSION,
    CACHE_TYPE,
    _DATA_START,
    _chain_paths,
    _decoded_audio_cache_path,
    _decoded_audio_cache_end,
    _decoded_preview_cache_path,
    _decoded_preview_video_cache_path,
    _latest_preview_temp_path,
    PREVIEW_AUDIO_MODE,
    _ensure_cache_root,
    _safe_name,
    _write_json_atomic,
    MiniMaxH3MotionContextDiskJoin,
    _cache_size_mb,
    _load_manifest_from_paths,
    _manifest_for_first,
    _truncate_chain,
    _final_frame_count,
    clear_full_batch_interrupt,
    full_batch_interrupt_requested,
    cache_full_batch_ref2va_segment,
    normalize_full_batch_export_profile,
    _find_ffmpeg,
    _resolve_full_batch_export_profile,
)
from .fl2va_engine import (
    normalize_mode as _normalize_generation_mode,
    cache_owner_id as _fl2va_cache_owner_id,
    make_fl2va_conditioning,
    sync_fl2va_manifest,
    cached_fl2va_ids,
    store_fl2va_segment,
    set_fl2va_validation,
    fl2va_cache_state,
    resolve_fl2va_previous_frame,
    drop_fl2va_cached_ids,
    fl2va_last_frame_path,
    fl2va_continuity_meta,
    continuity_signatures_for_segments,
    compact_fl2va_cache,
    fl2va_project_continuity_files,
    install_fl2va_project_continuity,
    cache_full_batch_fl2va_plan,
)
from .ref2va_independent import (
    cache_owner_id as _ref2va_independent_cache_owner_id,
    run as _run_ref2va_independent,
)

BUILD = "minimax-h3-extender-v3.2.2"
_LOG = logging.getLogger(__name__)
FPS = 24
AUDIO_LATENT_FPS = 40
CANVAS_MULTIPLE = 32
REF_IMAGE_SHORT_EDGE = 2048
REF_VIDEO_BASE_SHORT_EDGE = 768
REF_VIDEO_MAX_PIXELS = 768 * 1344
MAX_VIDEO_REFS = 3
MAX_STANDALONE_AUDIO_REFS = 3
MAX_REF_VIDEO_FRAMES = 362
MAX_MIXED_REF_ITEMS = 12
MIN_REF_AUDIO_SECONDS = 2.0

# Small metadata cache for native ComfyUI VIDEO inputs. It stores descriptors only,
# never decoded frames or video bytes.
_CONTINUE_VIDEO_INPUT_CACHE = {}


class _LazyUnconnected:
    """Sentinel used to distinguish an empty optional socket from a lazy input.

    ComfyUI passes ``None`` for a connected lazy input that has not been
    evaluated yet. An omitted optional socket never reaches the method, so its
    default value can safely use this distinct sentinel.
    """

    def __repr__(self):
        return "<unconnected>"


_LAZY_UNCONNECTED = _LazyUnconnected()
MAX_REF_AUDIO_SECONDS = 15.0
REF_AUDIO_TIMELINE_SPLIT_SECONDS = 5.0
MAX_CLIPS = 512
MAX_FL2VA_GUIDES = 3
DEFAULT_DURATION = 10.0
DEFAULT_MEGAPIXELS = 0.40
MAX_RESOLUTION = 4096
DEFAULT_SEED_MAX = (1 << 53) - 1  # exact integer range in browser JS

PROJECT_FORMAT = "MiniMax H3 Extender Project"
PROJECT_FORMAT_VERSION = 4
PROJECT_SUPPORTED_VERSIONS = {1, 2, 3, 4}
PROJECT_JSON_MAX_BYTES = 16 * 1024 * 1024
PROJECT_DOWNLOAD_TTL_SECONDS = 2 * 60 * 60
PROJECT_COPY_CHUNK = 8 * 1024 * 1024
MAX_IMAGE_REFS = MAX_REFERENCE_SLOTS
REFS_JSON_VERSION = 2
MAX_REF_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_LOCAL_MEDIA_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_CONTINUE_VIDEO_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024
LOCAL_REFS_VERSION = 1
CONTINUE_VIDEO_VERSION = 1
MAX_REF_PIXELS = 120_000_000
_PROJECT_DOWNLOADS = {}


def _purge_extender_cache_for_new_project():
    """Atomically detach the active Extender cache, then delete its old contents.

    New Project is deliberately broader than a per-owner cache reset: the Extender
    maintains a shared hash-addressed reference/media store under the same cache
    root, and those assets are project material too.  Moving the whole cache
    directory out of the active path first guarantees that the next project sees
    a completely clean namespace even if Windows delays deletion of an old file.
    """
    root = _ensure_cache_root()
    parent = root.parent
    tombstone = parent / f".{root.name}.new_project_{uuid.uuid4().hex}"
    moved = False

    try:
        if root.exists():
            os.replace(root, tombstone)
            moved = True
        root.mkdir(parents=True, exist_ok=True)
    except Exception:
        # If creating the fresh cache failed after the rename, restore the old
        # directory so the current project is not left half-reset.
        if moved and tombstone.exists() and not root.exists():
            try:
                os.replace(tombstone, root)
            except Exception:
                pass
        raise

    # Prepared project downloads live inside the cache tree that was just
    # detached; their in-memory tokens must not keep pointing at deleted files.
    _PROJECT_DOWNLOADS.clear()

    cleanup_pending = False
    stale_roots = []
    if moved:
        stale_roots.append(tombstone)
    # Retry any previous detached cache that Windows could not remove immediately.
    try:
        stale_roots.extend(
            path for path in parent.glob(f".{root.name}.new_project_*")
            if path not in stale_roots
        )
    except Exception:
        pass

    for stale in stale_roots:
        try:
            if stale.is_symlink() or stale.is_file():
                stale.unlink(missing_ok=True)
            else:
                shutil.rmtree(stale)
        except Exception as exc:
            cleanup_pending = True
            _LOG.warning("MiniMax H3 Extender: detached old cache cleanup pending: %s", exc)

    return {"cleanup_pending": bool(cleanup_pending)}


def _align_frame_count(n: int) -> int:
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def _video_latent_t(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def _duration_to_frames(seconds: float) -> int:
    raw = max(5, int(round(float(seconds) * FPS)))
    return _align_frame_count(raw)


def _empty_av_latent(width: int, height: int, frame_count: int):
    frame_count = _align_frame_count(frame_count)
    latent_t = _video_latent_t(frame_count)
    duration = frame_count / float(FPS)
    audio_t = round(duration * AUDIO_LATENT_FPS)
    device = comfy.model_management.intermediate_device()
    video = torch.zeros(
        [1, 24, latent_t, int(height) // 16, int(width) // 16],
        device=device,
    )
    audio = torch.zeros(
        [1, 32, 2, int(audio_t)],
        device=device,
    )
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def _manual_effective_resolution(width: int, height: int):
    """Snap Manual/fallback resolution to MiniMax H3's 32-pixel canvas grid."""
    step = CANVAS_MULTIPLE
    w = max(step, min(MAX_RESOLUTION, (int(width) // step) * step))
    h = max(step, min(MAX_RESOLUTION, (int(height) // step) * step))
    return w, h


def _validated_manual_canvas(manual):
    """Return the archived Manual fallback canvas, or None when it is unusable.

    The Manual fallback is one canvas, so both axes are accepted or rejected
    together. A pair that only satisfies one axis is rejected as a whole: an
    archived project must never mix a manual axis with the axis of the auto
    canvas it was rendered with.
    """
    if not isinstance(manual, dict):
        return None
    size = []
    for dimension in ("width", "height"):
        value = manual.get(dimension)
        if type(value) not in (int, float):
            return None
        if not math.isfinite(value) or value != int(value):
            return None
        pixels = int(value)
        if pixels < CANVAS_MULTIPLE or pixels > MAX_RESOLUTION:
            return None
        if pixels % CANVAS_MULTIPLE != 0:
            return None
        size.append(pixels)
    return size[0], size[1]


def _auto_resolution_from_dimensions(src_w: int, src_h: int, megapixels: float):
    """Auto resolution on H3's 32-pixel grid without exceeding the MP budget.

    H3's standard workflows use resolution_steps=32. For the Extender we snap
    DOWN to that grid rather than to the nearest value: this keeps every Auto
    canvas divisible by 32 while avoiding an upward size jump on borderline
    Dynamic-VRAM/AIMDO setups.

    Manual/fallback mode uses the same 32-pixel canvas grid, so every newly
    requested H3 resolution follows the same alignment rule.
    """
    src_w = int(src_w)
    src_h = int(src_h)
    if src_w <= 0 or src_h <= 0:
        raise ValueError("MiniMax H3 Extender: reference image has invalid dimensions.")

    mp = max(0.01, min(16.0, float(megapixels)))
    total = mp * 1024.0 * 1024.0
    scale_by = math.sqrt(total / float(src_w * src_h))
    scaled_w = float(src_w) * scale_by
    scaled_h = float(src_h) * scale_by

    if scaled_w > MAX_RESOLUTION or scaled_h > MAX_RESOLUTION:
        shrink = min(MAX_RESOLUTION / scaled_w, MAX_RESOLUTION / scaled_h)
        scaled_w *= shrink
        scaled_h *= shrink

    step = int(CANVAS_MULTIPLE)
    w = max(step, min(MAX_RESOLUTION, int(math.floor(scaled_w / step)) * step))
    h = max(step, min(MAX_RESOLUTION, int(math.floor(scaled_h / step)) * step))
    return w, h




def _refs_root():
    root = _ensure_cache_root() / "_refs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _ref_id_is_safe(value):
    value = str(value or "").lower()
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _ref_path(ref_id):
    ref_id = str(ref_id or "").lower()
    if not _ref_id_is_safe(ref_id):
        raise ValueError("MiniMax H3 Extender: invalid internal reference id.")
    return _refs_root() / f"{ref_id}.png"


def _local_media_root():
    root = _ensure_cache_root() / "_local_media_refs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _local_media_path(media_id):
    media_id = str(media_id or "").lower().strip()
    if not _ref_id_is_safe(media_id):
        raise ValueError("MiniMax H3 Extender: invalid local media reference id.")
    return _local_media_root() / f"{media_id}.bin"


def _normalize_media_descriptor(value, expected_kind=None):
    if not isinstance(value, dict):
        return None
    media_id = str(value.get("id") or value.get("media_id") or "").lower().strip()
    if not _ref_id_is_safe(media_id):
        return None
    kind = str(value.get("kind") or expected_kind or "").lower().strip()
    if expected_kind is not None:
        kind = str(expected_kind).lower().strip()
    if kind not in {"video", "audio"}:
        return None
    try:
        size_bytes = max(0, int(value.get("size_bytes", 0) or 0))
    except Exception:
        size_bytes = 0
    try:
        duration = max(0.0, float(value.get("duration", 0.0) or 0.0))
    except Exception:
        duration = 0.0
    try:
        width = max(0, int(value.get("width", 0) or 0))
        height = max(0, int(value.get("height", 0) or 0))
    except Exception:
        width = height = 0
    try:
        fps = max(0.0, float(value.get("fps", 0.0) or 0.0))
    except Exception:
        fps = 0.0
    try:
        frame_count = max(0, int(value.get("frame_count", 0) or 0))
    except Exception:
        frame_count = 0
    return {
        "id": media_id,
        "kind": kind,
        "original_name": str(value.get("original_name") or value.get("name") or f"local_ref.{kind}"),
        "size_bytes": size_bytes,
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "has_audio": bool(value.get("has_audio", False)),
        "video_codec": str(value.get("video_codec") or ""),
        "audio_codec": str(value.get("audio_codec") or ""),
    }


def _normalize_local_refs(value):
    raw = value if isinstance(value, dict) else {}
    out = {"version": LOCAL_REFS_VERSION, "images": [], "videos": [], "audios": []}
    seen = {"images": set(), "videos": set(), "audios": set()}
    specs = (("images", MAX_IMAGE_REFS), ("videos", MAX_VIDEO_REFS), ("audios", MAX_STANDALONE_AUDIO_REFS))
    for key, limit in specs:
        source = raw.get(key) if isinstance(raw.get(key), list) else []
        for item in source[:limit]:
            item = item if isinstance(item, dict) else {}
            try:
                slot = int(item.get("slot", 0) or 0)
            except Exception:
                slot = 0
            if slot < 1 or slot > limit or slot in seen[key]:
                continue
            if key == "images":
                payload = _normalize_ref_descriptor(item.get("ref", item.get("image")))
                if payload is None:
                    continue
                out[key].append({"slot": slot, "ref": payload})
            else:
                expected = "video" if key == "videos" else "audio"
                payload = _normalize_media_descriptor(item.get("media", item), expected)
                if payload is None:
                    continue
                out[key].append({"slot": slot, "media": payload})
            seen[key].add(slot)
    return out


def _probe_media_file(path, kind):
    path = Path(path)
    ffmpeg = _find_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    text = proc.stderr.decode("utf-8", errors="replace")
    kind = str(kind).lower().strip()
    video_lines = [line for line in text.splitlines() if " Video: " in line]
    audio_lines = [line for line in text.splitlines() if " Audio: " in line]
    if kind == "video" and not video_lines:
        raise ValueError("MiniMax H3 Extender: uploaded local video contains no readable video stream.")
    if kind == "audio" and not audio_lines:
        raise ValueError("MiniMax H3 Extender: uploaded local audio contains no readable audio stream.")

    duration = 0.0
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if match:
        duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))

    width = height = 0
    fps = 0.0
    video_codec = ""
    audio_codec = ""
    if video_lines:
        vline = video_lines[0]
        dims = re.search(r"(?<!\d)(\d{2,5})x(\d{2,5})(?!\d)", vline)
        if dims:
            width, height = int(dims.group(1)), int(dims.group(2))
        fps_match = re.search(r"(\d+(?:\.\d+)?)\s+fps", vline)
        if fps_match:
            fps = float(fps_match.group(1))
        codec_match = re.search(r"Video:\s*([^,\s]+)", vline)
        if codec_match:
            video_codec = str(codec_match.group(1) or "").strip()
    if audio_lines:
        codec_match = re.search(r"Audio:\s*([^,\s]+)", audio_lines[0])
        if codec_match:
            audio_codec = str(codec_match.group(1) or "").strip()
    frame_count = int(round(duration * fps)) if duration > 0.0 and fps > 0.0 else 0
    return {
        "duration": max(0.0, float(duration)),
        "width": max(0, int(width)),
        "height": max(0, int(height)),
        "fps": max(0.0, float(fps)),
        "frame_count": max(0, int(frame_count)),
        "has_audio": bool(audio_lines),
        "video_codec": video_codec,
        "audio_codec": audio_codec,
    }


def _store_uploaded_media(source_path, original_name, kind, min_duration=MIN_REF_AUDIO_SECONDS):
    source_path = Path(source_path)
    kind = str(kind).lower().strip()
    if kind not in {"video", "audio"}:
        raise ValueError("MiniMax H3 Extender: local media kind must be video or audio.")
    meta = _probe_media_file(source_path, kind)
    minimum = max(0.0, float(min_duration or 0.0))
    if float(meta.get("duration", 0.0) or 0.0) > 0.0 and float(meta["duration"]) + 1e-6 < minimum:
        raise ValueError(
            f"MiniMax H3 Extender: local {kind} reference is only {float(meta['duration']):.3f}s; "
            f"this input requires at least {minimum:.0f}s."
        )
    media_id = _hash_file(source_path)
    target = _local_media_path(media_id)
    if not target.exists():
        temp = _local_media_root() / f".upload_{uuid.uuid4().hex}.bin"
        shutil.copyfile(source_path, temp)
        try:
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    return {
        "id": media_id,
        "kind": kind,
        "original_name": str(original_name or f"local_ref.{kind}"),
        "size_bytes": int(target.stat().st_size),
        **meta,
    }


def _continue_video_from_native_input(video):
    """Convert a native ComfyUI VIDEO input into the persistent Clip 0 descriptor.

    The intended upstream is ComfyUI's native Load Video node. VideoFromFile
    exposes its underlying path through get_stream_source(), so the Extender can
    hash/copy/normalize it strictly disk-to-disk without decoding the complete
    source into RAM. Tensor-backed VIDEO objects are rejected because materializing
    them would defeat the memory invariant of Continue Existing Video.
    """
    if video is None:
        return None
    getter = getattr(video, "get_stream_source", None)
    if not callable(getter):
        raise ValueError(
            "MiniMax H3 Extender: continue_existing_video must be a native file-backed VIDEO input "
            "(for example ComfyUI Load Video)."
        )
    source = getter()
    if not isinstance(source, (str, os.PathLike)):
        raise ValueError(
            "MiniMax H3 Extender: continue_existing_video must be file-backed. "
            "Use ComfyUI Load Video so the source can stay on disk instead of being materialized in RAM."
        )
    source_path = Path(source)
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(
            f"MiniMax H3 Extender: continue_existing_video source is missing: {source_path}"
        )
    stat = source_path.stat()
    cache_key = (str(source_path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    cached = _CONTINUE_VIDEO_INPUT_CACHE.get(cache_key)
    if isinstance(cached, dict):
        normalized = _normalize_media_descriptor(cached, "video")
        if normalized is not None and _local_media_path(normalized["id"]).exists():
            return normalized

    descriptor = _store_uploaded_media(
        source_path, source_path.name or "continue_existing_video.mp4", "video", 0.0
    )
    _validate_continue_source_file_geometry(descriptor)
    _CONTINUE_VIDEO_INPUT_CACHE.clear()
    _CONTINUE_VIDEO_INPUT_CACHE[cache_key] = dict(descriptor)
    return descriptor


def _resolve_continue_video_selected_file(file_value):
    """Resolve one native Load Video selection inside ComfyUI's input tree."""
    selected = str(file_value or "").strip()
    if not selected:
        raise ValueError("MiniMax H3 Extender: Load Video has no selected file.")

    source_path = Path(folder_paths.get_annotated_filepath(selected))
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(
            f"MiniMax H3 Extender: continue_existing_video source is missing: {source_path}"
        )

    # Native Load Video exposes files from ComfyUI's input directory. Refuse a
    # crafted annotated path outside that tree. This resolver is also reused by
    # the Clip 0 frame picker, which streams the source file to the browser.
    input_root = Path(folder_paths.get_input_directory()).resolve()
    resolved = source_path.resolve()
    try:
        common = Path(os.path.commonpath([str(input_root), str(resolved)]))
    except Exception as exc:
        raise ValueError("MiniMax H3 Extender: invalid Load Video source path.") from exc
    if os.path.normcase(str(common)) != os.path.normcase(str(input_root)):
        raise ValueError("MiniMax H3 Extender: Load Video source must be inside ComfyUI input directory.")
    return resolved


def _probe_continue_video_file(file_value):
    """Probe a native Load Video selection for the frontend Clip 0 card.

    This is metadata-only: it never copies, decodes, normalizes, or stores the
    source. The real VIDEO object is still consumed on Queue by
    ``_continue_video_from_native_input``. Keeping the probe side-effect free
    means merely connecting a video cannot duplicate a multi-gigabyte source.
    """
    resolved = _resolve_continue_video_selected_file(file_value)

    meta = _probe_media_file(resolved, "video")
    stat = resolved.stat()
    # The id is only a lightweight frontend probe identity. It is intentionally
    # not the content hash used by the persistent media store, so probing does
    # not require reading the whole file. The descriptor never enters project
    # state until the real VIDEO input executes.
    probe_key = f"{resolved}\0{int(stat.st_size)}\0{int(stat.st_mtime_ns)}"
    probe_id = hashlib.sha256(probe_key.encode("utf-8", errors="surrogatepass")).hexdigest()
    return {
        "id": probe_id,
        "kind": "video",
        "original_name": resolved.name or "continue_existing_video.mp4",
        "size_bytes": int(stat.st_size),
        **meta,
    }


def _continue_video_from_state(value):
    """Return the optional non-generative Clip 0 video descriptor from clips_json."""
    if isinstance(value, dict):
        payload = value
    else:
        try:
            payload = json.loads(str(value or "{}"))
        except Exception:
            payload = {}
    if not isinstance(payload, dict):
        return None
    raw = payload.get("continue_existing_video")
    desc = _normalize_media_descriptor(raw, "video")
    if desc is None:
        return None
    desc["version"] = int(CONTINUE_VIDEO_VERSION)
    return desc


def _continue_resize_from_state(value):
    """Return Clip 0 working-resolution settings without adding a new ComfyUI socket."""
    if isinstance(value, dict):
        payload = value
    else:
        try:
            payload = json.loads(str(value or "{}"))
        except Exception:
            payload = {}
    raw = payload.get("continue_video_resize") if isinstance(payload, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    mode = str(raw.get("mode") or "original").strip().lower()
    if mode not in {"original", "auto", "manual"}:
        mode = "original"
    try:
        mp = max(0.01, min(16.0, float(raw.get("megapixels", DEFAULT_MEGAPIXELS))))
    except Exception:
        mp = float(DEFAULT_MEGAPIXELS)
    try:
        width = int(raw.get("width", 896) or 896)
    except Exception:
        width = 896
    try:
        height = int(raw.get("height", 576) or 576)
    except Exception:
        height = 576
    return {
        "mode": mode,
        "megapixels": mp,
        "width": width,
        "height": height,
    }


def _continue_target_resolution(desc, resize):
    """Resolve Clip 0's disk working size from source metadata and card settings."""
    source_width, source_height = _validate_continue_source_file_geometry(desc)
    settings = resize if isinstance(resize, dict) else {}
    mode = str(settings.get("mode") or "original").lower()
    if mode == "auto":
        width, height = _auto_resolution_from_dimensions(
            source_width,
            source_height,
            float(settings.get("megapixels", DEFAULT_MEGAPIXELS)),
        )
    elif mode == "manual":
        width, height = _manual_effective_resolution(
            int(settings.get("width", 896) or 896),
            int(settings.get("height", 576) or 576),
        )
    else:
        mode = "original"
        width, height = source_width, source_height
    _validate_continue_working_geometry(width, height, mode=mode)
    return int(width), int(height), mode


def _continue_source_working_path(data_path):
    """Owner-local normalized Clip 0 cache used by Motion Context and Final Decode."""
    return Path(data_path).with_suffix(".source.mkv")


def _continue_source_preview_video_path(data_path):
    return Path(data_path).with_suffix(".source.preview.video.mp4")


def _clear_continue_source_derivatives(data_path, *, remove_working=True):
    """Drop only derived Clip 0 files. The immutable uploaded source stays in local-media store."""
    paths = [
        _continue_source_preview_video_path(data_path),
        Path(data_path).with_suffix(".preview.mp4"),
        Path(data_path).with_suffix(".preview.video.mp4"),
    ]
    if remove_working:
        paths.append(_continue_source_working_path(data_path))
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass
    final_dir = Path(data_path).with_suffix(".final.video")
    if final_dir.exists():
        try:
            for child in final_dir.glob("source_*"):
                if child.is_file():
                    child.unlink(missing_ok=True)
        except Exception:
            pass


def _validate_continue_source_file_geometry(desc):
    """Validate only the immutable source file geometry; resizing is allowed afterwards."""
    width = int(desc.get("width", 0) or 0)
    height = int(desc.get("height", 0) or 0)
    if width < 2 or height < 2:
        raise ValueError(
            f"MiniMax H3 Extender: Clip 0 source has invalid dimensions {width}x{height}."
        )
    return width, height


def _validate_continue_working_geometry(width, height, *, mode="manual"):
    width = int(width)
    height = int(height)
    if width < 32 or height < 32:
        raise ValueError(
            f"MiniMax H3 Extender: Clip 0 working resolution is {width}x{height}; both dimensions must be at least 32 pixels."
        )
    if width > MAX_RESOLUTION or height > MAX_RESOLUTION:
        raise ValueError(
            f"MiniMax H3 Extender: Clip 0 working resolution is {width}x{height}; H3 supports at most "
            f"{MAX_RESOLUTION}x{MAX_RESOLUTION}."
        )
    if (width % 16) or (height % 16):
        hint = " Choose Auto / MP or Manual resize on the Clip 0 card." if str(mode) == "original" else ""
        raise ValueError(
            f"MiniMax H3 Extender: Clip 0 working resolution {width}x{height} is not compatible with "
            f"the H3 VideoVAE geometry; both dimensions must be divisible by 16.{hint}"
        )
    return width, height


def _validate_continue_source_geometry(desc):
    """Backward-compatible validator for an already-normalized Clip 0 descriptor."""
    width = int(desc.get("width", 0) or 0)
    height = int(desc.get("height", 0) or 0)
    return _validate_continue_working_geometry(width, height, mode=str(desc.get("resize_mode") or "manual"))


def _normalize_continue_source(data_path, desc, target_width, target_height, resize_mode="original"):
    """Create the disk working copy at the selected size and 24 fps without loading the full source in RAM."""
    desc = _normalize_media_descriptor(desc, "video")
    if desc is None:
        raise ValueError("MiniMax H3 Extender: invalid continue_existing_video descriptor.")
    source_width, source_height = _validate_continue_source_file_geometry(desc)
    width, height = _validate_continue_working_geometry(target_width, target_height, mode=resize_mode)
    source_path = _local_media_path(desc["id"])
    if not source_path.exists():
        raise FileNotFoundError(
            f"MiniMax H3 Extender: Clip 0 source '{desc['original_name']}' is missing from the internal media store."
        )

    working_path = _continue_source_working_path(data_path)
    temp_path = working_path.with_name(working_path.name + f".{uuid.uuid4().hex}.tmp.mkv")
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source_path),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", (
            f"fps={FPS}"
            if (source_width == width and source_height == height)
            else f"scale={width}:{height}:flags=lanczos,fps={FPS}"
        ),
        # High-quality working copy. Resize + FPS normalization happen in this
        # single disk-to-disk FFmpeg pass; the immutable source stays untouched.
        # original uploaded file remains untouched and is never kept in RAM.
        "-c:v", "libx264", "-preset", "fast", "-crf", "10", "-pix_fmt", "yuv420p",
        "-c:a", "flac", "-ac", "2", "-ar", "48000",
        str(temp_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not temp_path.exists() or temp_path.stat().st_size <= 0:
        detail = proc.stderr.decode("utf-8", errors="replace")[-4000:]
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"MiniMax H3 Extender: failed to normalize Clip 0 to {FPS} fps. {detail}"
        )
    meta = _probe_media_file(temp_path, "video")
    if int(meta.get("width", 0)) != width or int(meta.get("height", 0)) != height:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "MiniMax H3 Extender: Clip 0 working-copy resolution mismatch "
            f"({width}x{height} requested -> {meta.get('width')}x{meta.get('height')})."
        )
    if abs(float(meta.get("fps", 0.0) or 0.0) - float(FPS)) > 0.05:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"MiniMax H3 Extender: normalized Clip 0 reports {meta.get('fps')} fps instead of {FPS}."
        )
    os.replace(temp_path, working_path)
    normalized_frames = int(round(float(meta.get("duration", 0.0) or 0.0) * float(FPS)))
    if normalized_frames < 5:
        working_path.unlink(missing_ok=True)
        raise ValueError("MiniMax H3 Extender: Clip 0 is too short to provide H3 Motion Context.")
    return {
        "version": int(CONTINUE_VIDEO_VERSION),
        "id": str(desc["id"]),
        "original_name": str(desc.get("original_name") or "source video"),
        "width": width,
        "height": height,
        "source_width": int(source_width),
        "source_height": int(source_height),
        "resize_mode": str(resize_mode or "original"),
        "original_fps": float(desc.get("fps", 0.0) or 0.0),
        "fps": float(FPS),
        "duration": float(meta.get("duration", desc.get("duration", 0.0)) or 0.0),
        "frame_count": int(normalized_frames),
        "has_audio": bool(meta.get("has_audio", False)),
        "video_codec": str(desc.get("video_codec") or meta.get("video_codec") or ""),
        "audio_codec": str(desc.get("audio_codec") or meta.get("audio_codec") or ""),
        "working_codec": str(meta.get("video_codec") or "h264"),
    }



def _prepare_continue_source_random_access(
    data_path,
    manifest_path,
    manifest,
    clips,
    continue_existing_video,
    continue_video_resize,
    *,
    sequence_mode,
    owner,
):
    """Install/reuse Clip 0 for FL2VA or Ref2VA Motion OFF.

    Random-access modes still share the same Clip 0 contract as causal Ref2VA:
    one disk-backed 24-fps working copy, source geometry driving every generated
    clip, and a full generated-cache reset whenever the source or its effective
    working geometry changes. Only the generated cache is random-access; Clip 0
    remains the immutable root of the assembled timeline.
    """
    manifest = dict(manifest or {})
    previous_source = manifest.get("source_video") if isinstance(manifest.get("source_video"), dict) else None
    wanted_source_id = str(continue_existing_video.get("id") or "") if continue_existing_video is not None else ""
    previous_source_id = str(previous_source.get("id") or "") if previous_source is not None else ""

    target_width = target_height = 0
    target_resize_mode = "original"
    if continue_existing_video is not None:
        target_width, target_height, target_resize_mode = _continue_target_resolution(
            continue_existing_video,
            continue_video_resize,
        )

    source_changed = wanted_source_id != previous_source_id
    working_geometry_changed = bool(
        continue_existing_video is not None
        and previous_source is not None
        and (
            int(previous_source.get("width", 0) or 0) != int(target_width)
            or int(previous_source.get("height", 0) or 0) != int(target_height)
        )
    )
    source_working_changed = bool(source_changed or working_geometry_changed)

    if source_working_changed:
        if manifest.get("segments"):
            manifest = _truncate_chain(data_path, manifest_path, manifest, 0)
        # Both random-access engines use this sidecar directory for decoded
        # per-plan video/final caches. A changed Clip 0 invalidates every clip.
        try:
            shutil.rmtree(Path(data_path).with_suffix(".fl2va.video"), ignore_errors=True)
        except Exception:
            pass
        _clear_continue_source_derivatives(data_path, remove_working=True)
        manifest = dict(manifest)
        manifest.pop("source_video", None)
        manifest["sequence_mode"] = str(sequence_mode)
        manifest["updated_at"] = time.time()
        _write_json_atomic(manifest_path, manifest)
        for cfg in clips:
            cfg["validated"] = False

    source_meta = None
    if continue_existing_video is not None:
        working_source = _continue_source_working_path(data_path)
        if (
            not source_working_changed
            and previous_source is not None
            and working_source.exists()
            and str(previous_source.get("id") or "") == wanted_source_id
        ):
            source_meta = dict(previous_source)
            source_meta["resize_mode"] = str(target_resize_mode)
            source_meta["source_width"] = int(
                continue_existing_video.get("width", 0)
                or source_meta.get("source_width", 0)
                or 0
            )
            source_meta["source_height"] = int(
                continue_existing_video.get("height", 0)
                or source_meta.get("source_height", 0)
                or 0
            )
            _validate_continue_source_geometry(source_meta)
        else:
            _send_extender_progress(
                owner,
                -1,
                len(clips),
                "preparing",
                f"Preparing Clip 0 {target_width}x{target_height} @ {FPS} fps",
            )
            source_meta = _normalize_continue_source(
                data_path,
                continue_existing_video,
                target_width,
                target_height,
                target_resize_mode,
            )
        manifest = dict(manifest)
        manifest["source_video"] = dict(source_meta)
        manifest["sequence_mode"] = str(sequence_mode)
        manifest["updated_at"] = time.time()
        _write_json_atomic(manifest_path, manifest)

    if source_meta is not None:
        working_width, working_height = _validate_continue_source_geometry(source_meta)
        requested_resolution = {
            "width": int(working_width),
            "height": int(working_height),
            "mode": "source_video",
            "source_resize_mode": str(target_resize_mode),
            "guide_ref": None,
            "guide_src_width": int(continue_existing_video.get("width", 0) or 0),
            "guide_src_height": int(continue_existing_video.get("height", 0) or 0),
            "fallback": False,
            "megapixels": float(working_width * working_height) / 1_000_000.0,
        }
    else:
        requested_resolution = None

    return manifest, source_meta, requested_resolution, str(target_resize_mode), source_working_changed


def _decode_continue_tail_frames(working_path, width, height, frame_count):
    """Decode only the small final RGB window needed by VideoVAE."""
    frame_count = int(frame_count)
    seconds = max(0.25, (frame_count + 3) / float(FPS))
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg, "-v", "error", "-sseof", f"-{seconds:.9f}", "-i", str(working_path),
        "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"MiniMax H3 Extender: failed to decode Clip 0 tail. {detail}")
    frame_bytes = int(width) * int(height) * 3
    count = len(proc.stdout) // frame_bytes
    if count < frame_count:
        raise ValueError(
            f"MiniMax H3 Extender: Clip 0 contains only {count} decodable tail frames; "
            f"Motion Context is set to {frame_count} frames."
        )
    raw = np.frombuffer(proc.stdout[(count - frame_count) * frame_bytes:count * frame_bytes], dtype=np.uint8)
    raw = raw.reshape(frame_count, int(height), int(width), 3).copy()
    return torch.from_numpy(raw).float().div_(255.0)


def _decode_continue_tail_audio(working_path, audio_frames, audio_vae):
    """Decode only the requested final audio window, then AudioVAE-encode it."""
    audio_frames = max(1, int(audio_frames))
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    seconds = max(0.05, audio_frames / float(FPS))
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg, "-v", "error", "-sseof", f"-{seconds:.9f}", "-i", str(working_path),
        "-vn", "-ac", "2", "-ar", str(vae_sr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"MiniMax H3 Extender: failed to decode Clip 0 audio tail. {detail}")
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    wanted = max(1, int(round(seconds * vae_sr)))
    if arr.size >= 2:
        arr = arr[: (arr.size // 2) * 2].reshape(-1, 2)
    else:
        arr = np.zeros((0, 2), dtype=np.float32)
    if arr.shape[0] > wanted:
        arr = arr[-wanted:]
    elif arr.shape[0] < wanted:
        pad = np.zeros((wanted - arr.shape[0], 2), dtype=np.float32)
        arr = np.concatenate((pad, arr), axis=0)
    waveform = torch.from_numpy(np.ascontiguousarray(arr.T)).unsqueeze(0)
    return audio_vae.encode(waveform.movedim(1, -1))


def _build_continue_context_latent(vae, audio_vae, data_path, source_meta, context_frames, audio_context_frames):
    """Build Clip 0 bootstrap data for the first generated clip.

    The requested RGB tail is VideoVAE-encoded once and returned separately as
    one native H3 head-guide latent. A synthetic joint AV latent is still built
    only to reuse the existing end-aligned audio Motion Context calculation.
    A longer audio context therefore never forces the same amount of RGB video
    into RAM.
    """
    working_path = _continue_source_working_path(data_path)
    if not working_path.exists():
        raise FileNotFoundError("MiniMax H3 Extender: normalized Clip 0 cache is missing.")
    width = int(source_meta["width"])
    height = int(source_meta["height"])
    context_frames = int(context_frames)
    total_source_frames = int(source_meta.get("frame_count", 0) or 0)
    if total_source_frames < context_frames:
        raise ValueError(
            f"MiniMax H3 Extender: Clip 0 has {total_source_frames} frames at {FPS} fps, "
            f"but context_length requires {context_frames}."
        )

    frames = _decode_continue_tail_frames(working_path, width, height, context_frames)
    video_tail = vae.encode(frames)
    del frames
    if video_tail.ndim == 4:
        video_tail = video_tail.unsqueeze(0)
    expected_t = _video_latent_t(context_frames)
    if video_tail.ndim != 5 or int(video_tail.shape[2]) != int(expected_t):
        raise RuntimeError(
            "MiniMax H3 Extender: VideoVAE Clip 0 tail geometry is incompatible with Motion Context "
            f"(got {tuple(video_tail.shape)}, expected temporal T={expected_t})."
        )

    audio_frames = int(audio_context_frames) or int(context_frames)
    audio_frames = max(1, min(audio_frames, total_source_frames))
    audio_tail = None
    if bool(source_meta.get("has_audio", False)) and audio_vae is not None:
        audio_tail = _decode_continue_tail_audio(working_path, audio_frames, audio_vae)
        if audio_tail.ndim == 3:
            audio_tail = audio_tail.unsqueeze(0)

    synthetic_frames = _align_frame_count(max(context_frames, audio_frames))
    synthetic_video_t = _video_latent_t(synthetic_frames)
    synthetic_audio_t = int(round(synthetic_frames / float(FPS) * AUDIO_LATENT_FPS))
    if audio_tail is not None:
        while int(audio_tail.shape[-1]) > synthetic_audio_t:
            synthetic_frames += 17
            synthetic_video_t = _video_latent_t(synthetic_frames)
            synthetic_audio_t = int(round(synthetic_frames / float(FPS) * AUDIO_LATENT_FPS))

    video = torch.zeros(
        (int(video_tail.shape[0]), int(video_tail.shape[1]), int(synthetic_video_t), int(video_tail.shape[3]), int(video_tail.shape[4])),
        device=video_tail.device,
        dtype=video_tail.dtype,
    )
    video[:, :, -int(video_tail.shape[2]):] = video_tail
    audio = torch.zeros(
        (1, 32, 2, int(synthetic_audio_t)),
        device=video_tail.device,
        dtype=video_tail.dtype,
    )
    if audio_tail is not None:
        audio_tail = audio_tail.to(device=audio.device, dtype=audio.dtype)
        audio[..., -int(audio_tail.shape[-1]):] = audio_tail
    guide_latent = video_tail
    del audio_tail
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, guide_latent


def _continue_head_guide_conditioning(base_conditioning, motion_conditioning, guide_latent):
    """Replace Clip 0's synthetic per-token video Motion Context with one guide.

    This mirrors the native MiniMaxH3AddGuide contract for a multi-frame image
    batch anchored at frame 0: one VideoVAE latent under ``minimax_keyframes``.
    Audio conditioning produced by Motion Context is preserved unchanged so its
    tail remains end-aligned to the Clip 0 -> Clip 1 seam.
    """
    if guide_latent is None or getattr(guide_latent, "ndim", 0) != 5:
        raise ValueError("MiniMax H3 Extender: Clip 0 head guide latent is invalid.")

    out = []
    for index, item in enumerate(motion_conditioning):
        meta = dict(item[1])
        base_meta = {}
        if index < len(base_conditioning):
            base_item = base_conditioning[index]
            if isinstance(base_item, (list, tuple)) and len(base_item) > 1 and isinstance(base_item[1], dict):
                base_meta = base_item[1]

        # Motion Context's native path represents carried audio as an
        # audio-only minimax_keyframe. Its compatibility path stores audio in
        # minimax_refs instead, which is already present in ``meta`` and is
        # therefore left untouched here.
        audio_keyframes = []
        for keyframe in meta.get("minimax_keyframes", []) or []:
            if isinstance(keyframe, dict) and "audio_latent" in keyframe and "latent" not in keyframe:
                audio_keyframes.append(keyframe)

        keyframes = list(base_meta.get("minimax_keyframes", []) or [])
        keyframes.append({
            "resolved_frame_index": 0,
            "latent": guide_latent,
        })
        keyframes.extend(audio_keyframes)
        meta["minimax_keyframes"] = keyframes
        out.append([item[0], meta])

    return out


def _load_local_audio_media(desc, cache=None):
    desc = _normalize_media_descriptor(desc, "audio")
    if desc is None:
        raise ValueError("MiniMax H3 Extender: invalid local audio metadata.")
    cache = cache if isinstance(cache, dict) else {}
    key = ("audio", desc["id"])
    if key in cache:
        return cache[key]
    path = _local_media_path(desc["id"] )
    if not path.exists():
        raise FileNotFoundError(f"MiniMax H3 Extender: local audio '{desc['original_name']}' is missing.")
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg, "-v", "error", "-i", str(path), "-vn", "-t", str(MAX_REF_AUDIO_SECONDS),
        "-ac", "2", "-ar", "48000", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"MiniMax H3 Extender: failed to decode local audio '{desc['original_name']}'. {detail}")
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    if arr.size < 2:
        raise ValueError(f"MiniMax H3 Extender: local audio '{desc['original_name']}' decoded empty.")
    arr = arr[: (arr.size // 2) * 2].reshape(-1, 2).T.copy()
    audio = {"waveform": torch.from_numpy(arr).unsqueeze(0), "sample_rate": 48000}
    cache[key] = audio
    return audio


def _load_local_video_media(desc, frame_count, cache=None):
    desc = _normalize_media_descriptor(desc, "video")
    if desc is None:
        raise ValueError("MiniMax H3 Extender: invalid local video metadata.")
    cache = cache if isinstance(cache, dict) else {}
    wanted = max(5, min(int(frame_count or MAX_REF_VIDEO_FRAMES), MAX_REF_VIDEO_FRAMES))
    key = ("video", desc["id"], wanted)
    if key in cache:
        return cache[key]
    path = _local_media_path(desc["id"] )
    if not path.exists():
        raise FileNotFoundError(f"MiniMax H3 Extender: local video '{desc['original_name']}' is missing.")
    width = int(desc.get("width", 0) or 0)
    height = int(desc.get("height", 0) or 0)
    if width <= 0 or height <= 0:
        meta = _probe_media_file(path, "video")
        width, height = int(meta["width"]), int(meta["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"MiniMax H3 Extender: could not determine dimensions for local video '{desc['original_name']}'.")
    target_w, target_h = _adapt_ref_video_canvas(width, height)
    ffmpeg = _find_ffmpeg()
    vf = f"fps={FPS},scale={target_w}:{target_h}:flags=lanczos"
    cmd = [
        ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", vf,
        "-frames:v", str(wanted), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"MiniMax H3 Extender: failed to decode local video '{desc['original_name']}'. {detail}")
    frame_bytes = int(target_w) * int(target_h) * 3
    count = len(proc.stdout) // frame_bytes
    if count <= 0:
        raise ValueError(f"MiniMax H3 Extender: local video '{desc['original_name']}' decoded no frames.")
    raw = np.frombuffer(proc.stdout[:count * frame_bytes], dtype=np.uint8).reshape(count, target_h, target_w, 3).copy()
    video = torch.from_numpy(raw)
    cache[key] = video
    return video


def _empty_refs():
    return [None for _ in range(MAX_IMAGE_REFS)]


def _normalize_ref_descriptor(value):
    if not isinstance(value, dict):
        return None
    ref_id = str(value.get("id") or value.get("ref_id") or "").lower().strip()
    if not _ref_id_is_safe(ref_id):
        return None
    try:
        width = int(value.get("width", 0) or 0)
        height = int(value.get("height", 0) or 0)
    except Exception:
        width = height = 0
    try:
        size_bytes = int(value.get("size_bytes", 0) or 0)
    except Exception:
        size_bytes = 0
    source_id = str(value.get("source_id") or value.get("original_id") or ref_id).lower().strip()
    if not _ref_id_is_safe(source_id):
        source_id = ref_id

    def _adjustment(name):
        try:
            number = float(value.get(name, 100) or 100)
        except Exception:
            number = 100.0
        if not math.isfinite(number):
            number = 100.0
        return max(0.0, min(200.0, number))

    descriptor = {
        "id": ref_id,
        "source_id": source_id,
        "original_name": str(value.get("original_name") or value.get("name") or "reference.png"),
        "width": max(0, width),
        "height": max(0, height),
        "size_bytes": max(0, size_bytes),
        "saturation": _adjustment("saturation"),
        "contrast": _adjustment("contrast"),
        "brightness": _adjustment("brightness"),
    }
    external_signature = str(value.get("external_signature") or "").lower().strip()
    if _ref_id_is_safe(external_signature):
        descriptor["external_signature"] = external_signature
    return descriptor


def _normalize_ref_descriptors(refs):
    """Normalize nine stable logical ref slots without compacting holes."""
    source = list(refs or [])[:MAX_IMAGE_REFS]
    normalized = []
    for value in source:
        normalized.append(_normalize_ref_descriptor(value))
    normalized += [None] * (MAX_IMAGE_REFS - len(normalized))
    return normalized


def _parse_refs_json(raw):
    if isinstance(raw, dict):
        payload = raw
    else:
        try:
            payload = json.loads(str(raw or "{}"))
        except Exception:
            payload = {}
    values = payload.get("refs") if isinstance(payload, dict) else None
    if not isinstance(values, list):
        values = []
    refs = [_normalize_ref_descriptor(value) for value in values[:MAX_IMAGE_REFS]]
    refs += [None] * (MAX_IMAGE_REFS - len(refs))
    return _normalize_ref_descriptors(refs)


def _refs_json(refs):
    return json.dumps(
        {"version": REFS_JSON_VERSION, "refs": _normalize_ref_descriptors(refs)},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _refs_signature(refs):
    ids = [ref.get("id") if isinstance(ref, dict) else None for ref in _normalize_ref_descriptors(refs)]
    raw = json.dumps(ids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _reference_count(refs):
    return sum(1 for ref in refs or [] if ref is not None)


def _validate_reference_file(path):
    path = Path(path)
    with Image.open(path) as image:
        width, height = map(int, image.size)
        if width <= 0 or height <= 0:
            raise ValueError("MiniMax H3 Extender: reference image has invalid dimensions.")
        if width * height > MAX_REF_PIXELS:
            raise ValueError(
                f"MiniMax H3 Extender: reference image is too large ({width}x{height})."
            )
        image.verify()
    return width, height


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(PROJECT_COPY_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _store_uploaded_reference(source_path, original_name):
    """Normalize an uploaded reference to RGB PNG and store it content-addressed."""
    source_path = Path(source_path)
    temp_png = _refs_root() / f".upload_{uuid.uuid4().hex}.png"
    try:
        with Image.open(source_path) as source:
            source = ImageOps.exif_transpose(source)
            width, height = map(int, source.size)
            if width <= 0 or height <= 0:
                raise ValueError("MiniMax H3 Extender: reference image has invalid dimensions.")
            if width * height > MAX_REF_PIXELS:
                raise ValueError(
                    f"MiniMax H3 Extender: reference image is too large ({width}x{height})."
                )
            rgb = source.convert("RGB")
            rgb.save(temp_png, format="PNG", optimize=False, compress_level=4)

        ref_id = _hash_file(temp_png)
        target = _ref_path(ref_id)
        if target.exists():
            temp_png.unlink(missing_ok=True)
        else:
            os.replace(temp_png, target)
        return {
            "id": ref_id,
            "source_id": ref_id,
            "original_name": str(original_name or source_path.name or "reference.png"),
            "width": int(width),
            "height": int(height),
            "size_bytes": int(target.stat().st_size),
            "saturation": 100.0,
            "contrast": 100.0,
            "brightness": 100.0,
        }
    finally:
        try:
            temp_png.unlink(missing_ok=True)
        except Exception:
            pass



def _canonical_external_reference(image, slot_index):
    """Return the first IMAGE batch item as canonical uint8 RGB pixels + hash."""
    if not torch.is_tensor(image):
        raise ValueError(
            f"MiniMax H3 Extender: external Ref {int(slot_index)} is not a valid IMAGE tensor."
        )

    tensor = image.detach()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or int(tensor.shape[0]) < 1:
        raise ValueError(
            f"MiniMax H3 Extender: external Ref {int(slot_index)} has an invalid IMAGE shape."
        )

    frame = tensor[0].to(device="cpu", dtype=torch.float32)
    if int(frame.shape[-1]) == 1:
        frame = frame.repeat(1, 1, 3)
    elif int(frame.shape[-1]) >= 3:
        frame = frame[..., :3]
    else:
        raise ValueError(
            f"MiniMax H3 Extender: external Ref {int(slot_index)} must contain RGB image data."
        )

    height = int(frame.shape[0])
    width = int(frame.shape[1])
    if width <= 0 or height <= 0:
        raise ValueError(
            f"MiniMax H3 Extender: external Ref {int(slot_index)} has invalid dimensions."
        )
    if width * height > MAX_REF_PIXELS:
        raise ValueError(
            f"MiniMax H3 Extender: external Ref {int(slot_index)} is too large ({width}x{height})."
        )

    frame = torch.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    pixels = torch.round(frame * 255.0).to(torch.uint8).numpy()
    pixels = np.ascontiguousarray(pixels)

    digest = hashlib.sha256()
    digest.update(f"h3-external-ref-v1:{width}x{height}:rgb8:".encode("ascii"))
    digest.update(memoryview(pixels))
    return pixels, digest.hexdigest(), width, height


def _store_external_reference(image, slot_index, existing_ref=None):
    """Import one external IMAGE into the normal content-addressed ref store.

    ``external_signature`` hashes canonical RGB pixels before PNG encoding.  If
    the same connected image is seen on a later Queue, the current internal
    descriptor is kept untouched.  This also preserves any brightness/contrast/
    saturation edit made in the Extender while the upstream image is unchanged.
    """
    pixels, external_signature, width, height = _canonical_external_reference(
        image, slot_index
    )
    existing = _normalize_ref_descriptor(existing_ref)
    if existing is not None and existing.get("external_signature") == external_signature:
        current_path = _ref_path(existing.get("id"))
        source_path = _ref_path(existing.get("source_id") or existing.get("id"))
        if current_path.exists() and source_path.exists():
            return existing, False

    temp_png = _refs_root() / f".external_{uuid.uuid4().hex}.png"
    try:
        Image.fromarray(pixels, mode="RGB").save(
            temp_png,
            format="PNG",
            optimize=False,
            compress_level=4,
        )
        ref_id = _hash_file(temp_png)
        target = _ref_path(ref_id)
        if target.exists():
            temp_png.unlink(missing_ok=True)
        else:
            os.replace(temp_png, target)

        descriptor = {
            "id": ref_id,
            "source_id": ref_id,
            "original_name": f"External Ref {int(slot_index)}.png",
            "width": int(width),
            "height": int(height),
            "size_bytes": int(target.stat().st_size),
            "saturation": 100.0,
            "contrast": 100.0,
            "brightness": 100.0,
            "external_signature": external_signature,
        }
        return descriptor, True
    finally:
        try:
            temp_png.unlink(missing_ok=True)
        except Exception:
            pass


def _normalize_external_ref_pack(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("MiniMax H3 Extender: external reference pack is invalid.")

    raw_slots = value.get("slots")
    if not isinstance(raw_slots, (list, tuple)):
        raise ValueError("MiniMax H3 Extender: external reference pack has no slot list.")

    slots = list(raw_slots)[:MAX_IMAGE_REFS]
    slots += [None] * (MAX_IMAGE_REFS - len(slots))
    return {
        "type": REF_PACK_TYPE,
        "version": int(value.get("version", 1) or 1),
        "source": str(value.get("source") or "External reference pack"),
        "count": sum(1 for image in slots if image is not None),
        "slots": slots,
    }


def _local_picture_slot_reservations(clips):
    """Return global Picture slot numbers reserved by at least one clip-local ref."""
    reserved = set()
    for cfg in clips or []:
        local = _normalize_local_refs((cfg or {}).get("local_refs"))
        for item in local.get("images", []):
            try:
                slot = int(item.get("slot", 0) or 0)
            except Exception:
                slot = 0
            if 1 <= slot <= MAX_IMAGE_REFS:
                reserved.add(slot)
    return reserved


def _sync_refs_from_ref_pack(refs, pack, reserved_slots=None):
    """Inject connected external slots into the existing internal Ref N slots.

    Empty external slots are deliberately no-ops: they never clear or compact an
    internal reference. Connected slots keep their exact logical number.

    A slot already reserved by any clip-local Picture is skipped, not remapped and
    never treated as a fatal error. Local refs deliberately win so an external
    Reference Pack cannot block an otherwise valid render.
    """
    refs = _normalize_ref_descriptors(refs)
    if pack is None:
        return refs, [], []

    reserved_slots = {int(x) for x in (reserved_slots or set()) if 1 <= int(x) <= MAX_IMAGE_REFS}
    imported_slots = []
    skipped_slots = []
    for index, image in enumerate(pack.get("slots") or [], start=1):
        if index > MAX_IMAGE_REFS:
            break
        if image is None:
            continue
        if index in reserved_slots:
            skipped_slots.append(index)
            _LOG.warning(
                "H3 Extender: Reference Pack Ref %d ignored because Picture %d is reserved by a local clip reference.",
                index,
                index,
            )
            continue
        try:
            descriptor, changed = _store_external_reference(
                image,
                index,
                refs[index - 1],
            )
        except Exception as exc:
            raise ValueError(
                f"MiniMax H3 Extender: failed to import external Ref {index}: {exc}"
            ) from exc
        refs[index - 1] = descriptor
        if changed:
            imported_slots.append(index)

    return refs, imported_slots, skipped_slots


def _edit_internal_reference(source_id, original_name, brightness, contrast, saturation, external_signature=""):
    """Render absolute photographic adjustments from the immutable source ref.

    Every edited descriptor keeps ``source_id`` pointing at the pixels that were
    originally loaded. Re-opening the editor therefore has an actual baseline:
    Reset = 100/100/100 against those original pixels, rather than 100% against
    the already edited derivative.
    """
    source_id = str(source_id or "").lower().strip()
    if not _ref_id_is_safe(source_id):
        raise ValueError("MiniMax H3 Extender: invalid source reference id.")

    source_path = _ref_path(source_id)
    if not source_path.exists():
        raise ValueError("MiniMax H3 Extender: original reference image not found.")

    def _factor(value, label):
        try:
            number = float(value)
        except Exception as exc:
            raise ValueError(f"MiniMax H3 Extender: invalid {label} value.") from exc
        if not math.isfinite(number) or number < 0.0 or number > 200.0:
            raise ValueError(f"MiniMax H3 Extender: {label} must be between 0 and 200 percent.")
        return number, number / 100.0

    brightness_value, brightness_factor = _factor(brightness, "brightness")
    contrast_value, contrast_factor = _factor(contrast, "contrast")
    saturation_value, saturation_factor = _factor(saturation, "saturation")

    temp_png = _refs_root() / f".edit_{uuid.uuid4().hex}.png"
    try:
        with Image.open(source_path) as source:
            image = source.convert("RGB")
            width, height = map(int, image.size)
            if width <= 0 or height <= 0:
                raise ValueError("MiniMax H3 Extender: reference image has invalid dimensions.")
            if width * height > MAX_REF_PIXELS:
                raise ValueError(
                    f"MiniMax H3 Extender: reference image is too large ({width}x{height})."
                )

            # Keep the order identical to the browser preview filter chain.
            if abs(brightness_factor - 1.0) > 1e-9:
                image = ImageEnhance.Brightness(image).enhance(brightness_factor)
            if abs(contrast_factor - 1.0) > 1e-9:
                image = ImageEnhance.Contrast(image).enhance(contrast_factor)
            if abs(saturation_factor - 1.0) > 1e-9:
                image = ImageEnhance.Color(image).enhance(saturation_factor)

            image.save(temp_png, format="PNG", optimize=False, compress_level=4)

        new_id = _hash_file(temp_png)
        target = _ref_path(new_id)
        if target.exists():
            temp_png.unlink(missing_ok=True)
        else:
            os.replace(temp_png, target)

        descriptor = {
            "id": new_id,
            "source_id": source_id,
            "original_name": str(original_name or "reference.png"),
            "width": int(width),
            "height": int(height),
            "size_bytes": int(target.stat().st_size),
            "saturation": float(saturation_value),
            "contrast": float(contrast_value),
            "brightness": float(brightness_value),
        }
        external_signature = str(external_signature or "").lower().strip()
        if _ref_id_is_safe(external_signature):
            descriptor["external_signature"] = external_signature
        return descriptor
    finally:
        try:
            temp_png.unlink(missing_ok=True)
        except Exception:
            pass

def _store_project_reference(source_path, original_name):
    """Validate an archived PNG and preserve its exact bytes/hash on import."""
    source_path = Path(source_path)
    width, height = _validate_reference_file(source_path)
    ref_id = _hash_file(source_path)
    target = _ref_path(ref_id)
    if not target.exists():
        temp = _refs_root() / f".import_{uuid.uuid4().hex}.png"
        shutil.copyfile(source_path, temp)
        try:
            os.replace(temp, target)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except Exception:
                pass
    return {
        "id": ref_id,
        "source_id": ref_id,
        "original_name": str(original_name or "reference.png"),
        "width": int(width),
        "height": int(height),
        "size_bytes": int(target.stat().st_size),
        "saturation": 100.0,
        "contrast": 100.0,
        "brightness": 100.0,
    }


def _load_reference_tensor(ref):
    if not isinstance(ref, dict):
        raise ValueError("MiniMax H3 Extender: invalid internal reference metadata.")
    path = _ref_path(ref.get("id"))
    if not path.exists():
        raise FileNotFoundError(
            f"MiniMax H3 Extender: internal reference '{ref.get('original_name') or ref.get('id')}' is missing. "
            "Reload the reference image or load the portable .ext project that contains it."
        )
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0)


def _refs_from_project_payload(project_payload):
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    raw = extender.get("refs_json") if isinstance(extender, dict) else None
    if not raw:
        settings = extender.get("settings", {}) if isinstance(extender, dict) else {}
        raw = settings.get("refs_json") if isinstance(settings, dict) else None
    if not raw and isinstance(extender, dict) and isinstance(extender.get("references"), list):
        raw = {"version": REFS_JSON_VERSION, "refs": extender.get("references")}
    return _parse_refs_json(raw)


def _write_refs_to_project_payload(project_payload, refs):
    refs = _normalize_ref_descriptors(refs)
    extender = project_payload.setdefault("extender", {})
    raw = _refs_json(refs)
    extender["refs_json"] = raw
    extender["references"] = copy.deepcopy(refs)
    settings = extender.setdefault("settings", {})
    if isinstance(settings, dict):
        settings["refs_json"] = raw
    return refs


def _reference_dimensions(ref):
    if ref is None:
        return None
    if isinstance(ref, dict):
        try:
            width = int(ref.get("width", 0) or 0)
            height = int(ref.get("height", 0) or 0)
        except Exception:
            return None
        if width > 0 and height > 0:
            return width, height
        path = _ref_path(ref.get("id"))
        if path.exists():
            width, height = _validate_reference_file(path)
            ref["width"] = int(width)
            ref["height"] = int(height)
            return width, height
        return None
    if getattr(ref, "ndim", 0) >= 4:
        return int(ref.shape[2]), int(ref.shape[1])
    return None


def _select_resolution_guide(refs):
    """Ref 1 wins; otherwise the first available internal reference wins."""
    if refs and refs[0] is not None:
        return 1, refs[0]
    for index, image in enumerate(refs or [], start=1):
        if image is not None:
            return index, image
    return None, None


def _resolve_generation_resolution(resolution_mode, megapixels, width, height, refs):
    manual_w, manual_h = _manual_effective_resolution(width, height)
    mode = str(resolution_mode or "auto_from_ref")
    if mode == "manual":
        return {
            "width": manual_w,
            "height": manual_h,
            "mode": "manual",
            "guide_ref": None,
            "guide_src_width": 0,
            "guide_src_height": 0,
            "fallback": False,
            "megapixels": float(megapixels),
        }

    guide_index, guide = _select_resolution_guide(refs)
    dims = _reference_dimensions(guide) if guide is not None else None
    if guide is None or dims is None:
        return {
            "width": manual_w,
            "height": manual_h,
            "mode": "manual_fallback",
            "guide_ref": None,
            "guide_src_width": 0,
            "guide_src_height": 0,
            "fallback": True,
            "megapixels": float(megapixels),
        }

    src_w, src_h = dims
    resolved_w, resolved_h = _auto_resolution_from_dimensions(src_w, src_h, megapixels)
    return {
        "width": resolved_w,
        "height": resolved_h,
        "mode": "auto_from_ref",
        "guide_ref": int(guide_index),
        "guide_src_width": int(src_w),
        "guide_src_height": int(src_h),
        "fallback": False,
        "megapixels": float(megapixels),
    }

def _resolution_from_manifest(manifest):
    """Physical latent-cache resolution stored by Disk Join.

    With Refine enabled this is the *refined/upscaled* geometry. Keep this
    helper for cache-compatibility checks only; UI/project resolution must use
    ``_base_resolution_from_manifest`` instead.
    """
    if not isinstance(manifest, dict):
        return None
    geom = manifest.get("geometry")
    if not isinstance(geom, dict):
        return None
    try:
        w = int(geom.get("video_w", 0)) * 16
        h = int(geom.get("video_h", 0)) * 16
    except Exception:
        return None
    if w <= 0 or h <= 0:
        return None
    return {"width": w, "height": h}


def _base_resolution_from_manifest(manifest):
    """Generation/input resolution represented by the workflow controls.

    v3 Refine caches intentionally store an upscaled physical latent geometry,
    while the first H3 pass and the visible resolution widgets stay at the base
    project resolution.  Never feed the refined cache geometry back into those
    controls after refresh/save/load.
    """
    if isinstance(manifest, dict):
        base = manifest.get("base_resolution")
        if isinstance(base, dict):
            try:
                w = int(base.get("width", 0))
                h = int(base.get("height", 0))
            except Exception:
                w = h = 0
            if w > 0 and h > 0:
                return {"width": w, "height": h}
    # Backward compatibility for all pre-v3 caches and any legacy manifest
    # that predates explicit base_resolution metadata.
    return _resolution_from_manifest(manifest)


def _resize(image, width: int, height: int):
    samples = image[..., :3].movedim(-1, 1)
    if samples.dtype == torch.uint8:
        samples = samples.float().div_(255.0)
    samples = comfy.utils.common_upscale(
        samples, int(width), int(height), "lanczos", "disabled"
    )
    return samples.movedim(1, -1)


def _adapt_ref_video_canvas(width: int, height: int):
    """Native H3 Ref2VA reference-video canvas (ComfyUI compatible).

    Reference videos use a 768-pixel short edge with a 768x1344 pixel-area
    ceiling, then snap each axis to the H3 32-pixel canvas grid.
    """
    width = max(1, int(width))
    height = max(1, int(height))
    ratio = width / float(height)
    if ratio >= 1.0:
        nominal_w, nominal_h = REF_VIDEO_BASE_SHORT_EDGE * ratio, REF_VIDEO_BASE_SHORT_EDGE
    else:
        nominal_w, nominal_h = REF_VIDEO_BASE_SHORT_EDGE, REF_VIDEO_BASE_SHORT_EDGE / ratio
    if nominal_w * nominal_h > REF_VIDEO_MAX_PIXELS:
        scale = math.sqrt(REF_VIDEO_MAX_PIXELS / float(nominal_w * nominal_h))
        nominal_w *= scale
        nominal_h *= scale
    return (
        max(CANVAS_MULTIPLE, round(nominal_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(nominal_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


def _normalize_ref_video_fps(value, label: str):
    try:
        fps = float(value)
    except Exception:
        fps = float(FPS)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(
            f"MiniMax H3 Extender: {label} must be a positive source FPS value; got {value!r}."
        )
    return fps


def _ref_video_h3_frame_count(video_frames, source_fps: float, label: str):
    """Return the H3 24-fps frame count without materializing a resampled batch."""
    fps = _normalize_ref_video_fps(source_fps, label)
    if not torch.is_tensor(video_frames) or video_frames.ndim != 4:
        raise ValueError(f"MiniMax H3 Extender: {label} must be an IMAGE batch [frames,H,W,C].")
    source_count = int(video_frames.shape[0])
    if abs(fps - float(FPS)) < 1e-6 or source_count <= 1:
        return fps, source_count
    duration = source_count / fps
    return fps, max(1, int(round(duration * float(FPS))))


def _take_ref_video_h3_frames(video_frames, source_fps: float, start: int, end: int):
    """Materialize only the requested H3-frame window from a source video."""
    start = max(0, int(start))
    end = max(start, int(end))
    if end <= start:
        return video_frames[:0]
    if abs(float(source_fps) - float(FPS)) < 1e-6 or int(video_frames.shape[0]) <= 1:
        return video_frames[start:end]

    positions = torch.arange(
        start, end, device=video_frames.device, dtype=torch.float32
    )
    idx = torch.round(positions * (float(source_fps) / float(FPS))).to(torch.long)
    idx = torch.clamp(idx, 0, int(video_frames.shape[0]) - 1)
    return video_frames.index_select(0, idx)


def _resize_ref_video_h3_frames(
    video_frames, source_fps: float, count: int, width: int, height: int, chunk_frames: int = 32
):
    """Resize a bounded H3 prefix without a full 24-fps intermediate tensor."""
    count = max(0, int(count))
    if count <= 0:
        return video_frames[:0, :int(height), :int(width), :3]
    chunk_frames = max(1, int(chunk_frames))
    out = torch.empty(
        (count, int(height), int(width), 3),
        device=video_frames.device,
        dtype=(torch.float32 if video_frames.dtype == torch.uint8 else video_frames.dtype),
    )
    for start in range(0, count, chunk_frames):
        end = min(count, start + chunk_frames)
        source_chunk = _take_ref_video_h3_frames(video_frames, source_fps, start, end)
        resized_chunk = _resize(source_chunk, width, height)
        out[start:end].copy_(resized_chunk)
        del source_chunk, resized_chunk
    return out


def _resize_ref_video_qwen_frames(
    video_frames, source_fps: float, count: int, width: int, height: int
):
    """Resize only the half-second Qwen samples for a cached video latent."""
    sample_step = max(1, FPS // 2)
    target_positions = list(range(0, int(count), sample_step))
    if not target_positions:
        return video_frames[:0, :int(height), :int(width), :3], target_positions

    if abs(float(source_fps) - float(FPS)) < 1e-6 or int(video_frames.shape[0]) <= 1:
        selected = video_frames[target_positions]
    else:
        positions = torch.tensor(
            target_positions, device=video_frames.device, dtype=torch.float32
        )
        idx = torch.round(positions * (float(source_fps) / float(FPS))).to(torch.long)
        idx = torch.clamp(idx, 0, int(video_frames.shape[0]) - 1)
        selected = video_frames.index_select(0, idx)
    resized = _resize(selected, width, height)
    return resized, target_positions

def _audio_duration_seconds(audio):
    if not isinstance(audio, Mapping) or "waveform" not in audio:
        raise ValueError("MiniMax H3 Extender: invalid AUDIO reference payload.")
    waveform = audio["waveform"]
    if not torch.is_tensor(waveform) or waveform.ndim < 2:
        raise ValueError("MiniMax H3 Extender: invalid AUDIO waveform tensor.")
    sr = int(audio.get("sample_rate", 0) or 0)
    if sr <= 0:
        raise ValueError("MiniMax H3 Extender: invalid AUDIO sample rate.")
    return float(waveform.shape[-1]) / float(sr)


def _slice_ref_audio(audio, start_seconds: float, duration_seconds: float, label: str, require_full: bool):
    """Return an AUDIO payload cropped before Audio-VAE encoding.

    require_full=True is available for callers that need exact source coverage.
    Standalone timeline refs and video soundtracks use require_full=False so a
    source may end naturally inside the requested window.
    """
    if not isinstance(audio, Mapping) or "waveform" not in audio:
        raise ValueError(f"MiniMax H3 Extender: {label} is not a valid AUDIO payload.")
    waveform = audio["waveform"]
    if not torch.is_tensor(waveform) or waveform.ndim < 2:
        raise ValueError(f"MiniMax H3 Extender: {label} has an invalid waveform tensor.")
    sr = int(audio.get("sample_rate", 0) or 0)
    if sr <= 0:
        raise ValueError(f"MiniMax H3 Extender: {label} has an invalid sample rate.")

    start_seconds = max(0.0, float(start_seconds))
    duration_seconds = max(0.0, float(duration_seconds))
    total_samples = int(waveform.shape[-1])
    start = int(round(start_seconds * sr))
    wanted = max(1, int(round(duration_seconds * sr)))

    if start >= total_samples:
        total_seconds = total_samples / float(sr)
        raise ValueError(
            f"MiniMax H3 Extender: {label} is exhausted at {total_seconds:.3f}s; "
            f"the current clip needs audio starting at {start_seconds:.3f}s."
        )

    available = total_samples - start
    if require_full and available < wanted:
        total_seconds = total_samples / float(sr)
        required_end = start_seconds + duration_seconds
        raise ValueError(
            f"MiniMax H3 Extender: {label} is too short for the current clip. "
            f"Source duration is {total_seconds:.3f}s but this clip needs the window "
            f"{start_seconds:.3f}s -> {required_end:.3f}s."
        )

    end = min(total_samples, start + wanted)
    return {
        "waveform": waveform[..., start:end],
        "sample_rate": sr,
    }


def _encode_ref_audio(audio_vae, audio):
    """Encode one already-cropped H3 audio reference."""
    waveform = audio["waveform"]  # [B, C, L]
    sr = int(audio["sample_rate"])
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sr != vae_sr:
        waveform = torchaudio.functional.resample(waveform, sr, vae_sr)
    latent = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
    return latent, int(latent.shape[-1])


def _prepare_standalone_audio_refs(
    audio_vae,
    ref_audios,
    clip_start_seconds: float,
    clip_duration_seconds: float,
    cache=None,
    full_audio_slots=None,
    log_timeline=False,
):
    """Build per-clip standalone audio refs without reusing illegal long audio.

    Reusable refs start at 0 for every clip. A source is treated as a timeline
    only when it is longer than both the 5s split threshold and the current
    H3-aligned clip duration; timeline offsets are supplied by the clip plan
    (which accounts for nominal Motion Context overlap when enabled). Slots
    listed in full_audio_slots are clip-local references: they always start at
    0 and keep the complete source up to H3's cumulative 15s audio-reference
    limit. Short reusable references retain their existing behavior.
    """
    active = [
        (slot, audio)
        for slot, audio in enumerate(list(ref_audios or [])[:MAX_STANDALONE_AUDIO_REFS], start=1)
        if audio is not None
    ]
    if not active:
        return [], [], []
    if audio_vae is None:
        raise ValueError(
            "MiniMax H3 Extender: standalone audio reference inputs are connected but audio_vae is not. "
            "Connect the MiniMax H3 Audio VAE to audio_vae."
        )

    clip_duration_seconds = float(clip_duration_seconds)
    # clip_start_seconds may be a scalar (legacy/global timeline) or a mapping
    # {logical_audio_slot: start_seconds}. The mapping form lets each long
    # standalone Audio reference keep its own independent timeline cursor.
    clip_start_offsets = clip_start_seconds if isinstance(clip_start_seconds, dict) else None
    default_clip_start = 0.0 if clip_start_offsets is not None else float(clip_start_seconds)
    full_audio_slots = {int(slot) for slot in (full_audio_slots or [])}
    prepared = []
    total_effective_audio = 0.0

    for slot, audio in active:
        label = f"ref_audio_{slot}"
        source_duration = _audio_duration_seconds(audio)
        force_full_reference = int(slot) in full_audio_slots
        timeline_mode = (
            not force_full_reference
            and source_duration > max(
                REF_AUDIO_TIMELINE_SPLIT_SECONDS,
                clip_duration_seconds,
            ) + 1e-6
        )

        if force_full_reference:
            # Clip-local audio is a true H3 reference for this card, not a
            # multi-clip timeline. Keep the complete source regardless of the
            # generated clip duration, bounded only by H3's 15s ref-audio limit.
            start = 0.0
            duration = min(source_duration, MAX_REF_AUDIO_SECONDS)
            sliced = _slice_ref_audio(audio, start, duration, label, require_full=False)
        elif timeline_mode:
            # A true timeline must fit inside H3's per-reference 15s limit for
            # each card. Silently consuming only the first 15s while advancing
            # by a longer card duration would skip source audio between clips.
            if clip_duration_seconds > MAX_REF_AUDIO_SECONDS + 1e-6:
                raise ValueError(
                    f"MiniMax H3 Extender: {label} cannot cover this clip as one H3 audio reference: "
                    f"effective clip duration is {clip_duration_seconds:.3f}s, above the {MAX_REF_AUDIO_SECONDS:.0f}s reference-audio limit."
                )
            start = float(clip_start_offsets.get(slot, 0.0)) if clip_start_offsets is not None else default_clip_start
            remaining = max(0.0, source_duration - start)

            # A timeline ref is allowed to end inside the current clip. Use the
            # available tail instead of requiring the source to cover the whole
            # generated clip. Once less than H3's minimum usable reference-audio
            # duration remains, this logical Audio slot is simply absent for the
            # current/subsequent clips; the timeline is never looped or restarted.
            # Keep a small margin for sample-index rounding in _slice_ref_audio.
            if remaining < MIN_REF_AUDIO_SECONDS + 1e-3:
                continue

            duration = min(clip_duration_seconds, remaining, MAX_REF_AUDIO_SECONDS)
            sliced = _slice_ref_audio(audio, start, duration, label, require_full=False)
        else:
            # Preserve classic short-reference behavior across every clip, but
            # never feed more audio than the current generated clip requires.
            start = 0.0
            duration = min(source_duration, clip_duration_seconds, MAX_REF_AUDIO_SECONDS)
            sliced = _slice_ref_audio(audio, start, duration, label, require_full=False)

        effective_duration = _audio_duration_seconds(sliced)
        if effective_duration + 1e-6 < MIN_REF_AUDIO_SECONDS:
            raise ValueError(
                f"MiniMax H3 Extender: {label} provides only {effective_duration:.3f}s for this clip; "
                f"MiniMax H3 reference audio requires at least {MIN_REF_AUDIO_SECONDS:.0f}s."
            )
        total_effective_audio += effective_duration
        prepared.append((slot, sliced, start, duration, timeline_mode, id(audio["waveform"])))

    if total_effective_audio > MAX_REF_AUDIO_SECONDS + 1e-6:
        raise ValueError(
            "MiniMax H3 Extender: the standalone audio references for this clip total "
            f"{total_effective_audio:.3f}s, above MiniMax H3's {MAX_REF_AUDIO_SECONDS:.0f}s cumulative audio-reference limit."
        )

    ref_items = []
    ref_blocks = []
    cache = cache if isinstance(cache, dict) else {}
    for slot, sliced, start, duration, timeline_mode, source_waveform_id in prepared:
        waveform = sliced["waveform"]
        sr = int(sliced["sample_rate"])
        if log_timeline and timeline_mode:
            _LOG.info(
                "H3 Audio Timeline: ref_audio_%d source %.3f–%.3fs",
                slot, start, start + waveform.shape[-1] / float(sr),
            )
        # Short reusable refs with equal clip durations can reuse their encoded
        # latent; long timeline refs naturally use a different start each card.
        key = (
            int(slot),
            int(source_waveform_id),
            int(sr),
            int(waveform.shape[-1]),
            round(float(start), 6),
            round(float(duration), 6),
            bool(timeline_mode),
        )
        cached = cache.get(key)
        if cached is None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, sliced)
            cache[key] = (audio_latent, int(ref_audio_t))
        else:
            audio_latent, ref_audio_t = cached
        ref_items.append({"type": "audio"})
        ref_blocks.append(
            {
                "kind": "audio",
                "ref_audio_t": int(ref_audio_t),
                "audio_latent": audio_latent,
            }
        )
    return ref_items, ref_blocks, [int(slot) for slot, *_ in prepared]


_AUDIO_TAG_RE = re.compile(r"<Audio\s+(\d+)>", re.IGNORECASE)


def _select_standalone_audio_refs_for_prompt(prompt: str, ref_audios):
    """Select standalone Audio refs for one clip without accidental stacking.

    Rules:
    - With exactly one connected standalone audio ref, that ref is always used.
      This preserves the long-audio timeline behavior across every clip even if
      a prompt contains a stale/different <Audio N> tag.
    - With several connected refs, matching <Audio N> tags explicitly select
      the requested refs for that clip.
    - With several connected refs and no matching <Audio N> tag, only the first
      connected logical slot is used as the deterministic default. This avoids
      silently stacking every connected audio reference on the same clip.
    """
    audios = list(ref_audios or [])[:MAX_STANDALONE_AUDIO_REFS]
    if len(audios) < MAX_STANDALONE_AUDIO_REFS:
        audios.extend([None] * (MAX_STANDALONE_AUDIO_REFS - len(audios)))

    referenced = {
        int(match.group(1))
        for match in _AUDIO_TAG_RE.finditer(str(prompt or ""))
        if 1 <= int(match.group(1)) <= MAX_STANDALONE_AUDIO_REFS
    }
    connected = sorted(
        slot
        for slot, audio in enumerate(audios, start=1)
        if audio is not None
    )

    if not connected:
        selected_slots = []
    elif len(connected) == 1:
        # A single connected ref is the sequence/global ref. In particular, a
        # long source keeps advancing through the clip timeline independently of
        # Audio tags left in individual prompts.
        selected_slots = list(connected)
    else:
        selected_slots = sorted(referenced & set(connected))
        if not selected_slots:
            # Several refs with no usable explicit tag: choose the first logical
            # connected slot instead of combining all refs and causing an
            # unexpected layered/superimposed audio conditioning.
            selected_slots = [connected[0]]

    selected_set = set(selected_slots)
    selected = [
        audio if slot in selected_set else None
        for slot, audio in enumerate(audios, start=1)
    ]
    return selected, selected_slots


def _build_standalone_audio_clip_plan(clips, ref_audios, overlap_frames=0):
    """Precompute per-clip Audio selection and independent source offsets.

    Each logical standalone Audio slot owns an integer-frame timeline cursor.
    A slot advances only on cards that select it. With Motion Context, each
    subsequent window includes its nominal overlap, so the first retained
    frame follows the previous window instead of skipping that audio.
    Validated/cached cards remain in the plan even when sampling skips them.
    Independent Ref2VA uses the default zero overlap.
    """
    end_frames = {slot: 0 for slot in range(1, MAX_STANDALONE_AUDIO_REFS + 1)}
    overlap_frames = max(0, int(overlap_frames))
    plan = []
    for clip_cfg in clips:
        selected_ref_audios, selected_audio_slots = _select_standalone_audio_refs_for_prompt(
            clip_cfg.get("prompt", ""), ref_audios
        )
        frame_count = _duration_to_frames(clip_cfg["duration"])
        offsets = {}
        for slot in selected_audio_slots:
            start_frame = max(0, end_frames[slot] - overlap_frames)
            offsets[slot] = start_frame / float(FPS)
            end_frames[slot] = start_frame + frame_count
        plan.append((selected_ref_audios, selected_audio_slots, offsets))
    return plan


def _prepare_shared_refs(
    vae,
    audio_vae,
    width: int,
    height: int,
    ref_image_size: str,
    refs,
    ref_videos=None,
    ref_video_fps=None,
    ref_video_audios=None,
    standalone_audio_count=0,
    frame_count=None,
    cached_image_blocks=None,
    cached_video_blocks=None,
):
    """Encode shared H3 Ref2VA image/video refs and paired soundtracks.

    Standalone audio is deliberately prepared per clip by
    _prepare_standalone_audio_refs(), because long sources advance through the
    sequence timeline. Image/video payloads remain cached across equal-duration
    cards so this feature does not force expensive visual re-encoding.
    """
    active_images = [
        (slot, image)
        for slot, image in enumerate(refs, start=1)
        if image is not None
    ]
    ref_videos = list(ref_videos or [])[:MAX_VIDEO_REFS]
    ref_video_fps = list(ref_video_fps or [])[:MAX_VIDEO_REFS]
    ref_video_audios = list(ref_video_audios or [])[:MAX_VIDEO_REFS]

    active_videos = []
    for slot, video in enumerate(ref_videos, start=1):
        fps_hint = ref_video_fps[slot - 1] if slot - 1 < len(ref_video_fps) else float(FPS)
        soundtrack = ref_video_audios[slot - 1] if slot - 1 < len(ref_video_audios) else None
        if video is None:
            if soundtrack is not None:
                raise ValueError(
                    f"MiniMax H3 Extender: ref_video_audio_{slot} is connected but ref_video_{slot} is not. "
                    "Pair each video soundtrack with the same-numbered reference video."
                )
            continue
        active_videos.append((slot, video, fps_hint, soundtrack))

    mixed_ref_count = len(active_images) + len(active_videos) + int(standalone_audio_count or 0)
    if mixed_ref_count > MAX_MIXED_REF_ITEMS:
        raise ValueError(
            f"MiniMax H3 Extender: H3 Ref2VA supports at most {MAX_MIXED_REF_ITEMS} mixed reference items; got {mixed_ref_count}."
        )
    if any(soundtrack is not None for _, _, _, soundtrack in active_videos) and audio_vae is None:
        raise ValueError(
            "MiniMax H3 Extender: reference-video soundtrack inputs are connected but audio_vae is not. "
            "Connect the MiniMax H3 Audio VAE to audio_vae."
        )

    ref_items = []
    ref_blocks = []
    active_picture_slots = []
    active_video_slots = []

    # Official Ref2VA presentation order starts with images.
    for image_index, (slot, ref) in enumerate(active_images):
        img = _load_reference_tensor(ref) if isinstance(ref, dict) else ref
        h, w = int(img.shape[1]), int(img.shape[2])
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt((int(width) * int(height)) / float(w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / float(min(w, h)))

        tw = max(
            CANVAS_MULTIPLE,
            round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
        )
        th = max(
            CANVAS_MULTIPLE,
            round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
        )

        resized = _resize(img[:1], tw, th)
        cached_block = (
            cached_image_blocks[image_index]
            if cached_image_blocks is not None and image_index < len(cached_image_blocks)
            else None
        )
        if (
            isinstance(cached_block, dict)
            and cached_block.get("kind") == "image"
            and cached_block.get("latent") is not None
        ):
            z = cached_block.get("latent")
        else:
            z = vae.encode(resized)
        ref_items.append({"type": "image", "data": resized})
        active_picture_slots.append(int(slot))
        ref_blocks.append(
            {
                "kind": "image",
                "latent_h": th // 16,
                "latent_w": tw // 16,
                "latent": z,
            }
        )

    # Then reference videos, exactly like ComfyUI's native H3 Ref2VA node.
    target_frames = int(frame_count) if frame_count is not None else MAX_REF_VIDEO_FRAMES
    target_frames = max(5, min(target_frames, MAX_REF_VIDEO_FRAMES))
    total_ref_video_frames = 0
    for video_index, (slot, video_frames, source_fps, soundtrack) in enumerate(active_videos):
        source_fps, full_h3_frames = _ref_video_h3_frame_count(
            video_frames, source_fps, f"ref_video_{slot}"
        )
        if int(full_h3_frames) < int(2 * FPS):
            raise ValueError(
                f"MiniMax H3 Extender: ref_video_{slot} is shorter than MiniMax H3's 2-second minimum at 24 fps."
            )

        vh, vw = int(video_frames.shape[1]), int(video_frames.shape[2])
        cw, ch = _adapt_ref_video_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

        # Crop to the requested clip duration and H3 17k+5 grid BEFORE any
        # expensive Lanczos resize. This preserves the exact former prefix but
        # never processes frames that will be discarded afterwards.
        n = min(int(full_h3_frames), int(target_frames))
        while n >= 5 and n % 17 != 5:
            n -= 1
        if n < 5:
            raise ValueError(
                f"MiniMax H3 Extender: ref_video_{slot} cannot be aligned to the H3 17k+5 frame grid."
            )
        total_ref_video_frames += n
        if total_ref_video_frames > MAX_REF_VIDEO_FRAMES:
            raise ValueError(
                "MiniMax H3 Extender: total effective reference-video duration exceeds MiniMax H3's 15-second limit."
            )

        cached_block = (
            cached_video_blocks[video_index]
            if cached_video_blocks is not None and video_index < len(cached_video_blocks)
            else None
        )
        latent_cached = (
            isinstance(cached_block, dict)
            and str(cached_block.get("kind") or "").startswith("video")
            and cached_block.get("latent") is not None
        )
        if latent_cached:
            z = cached_block.get("latent")
            # A cached VAE latent only needs the sparse Qwen presentation frames.
            # Resize those samples directly instead of rebuilding all n RGB frames.
            qwen_frames, sample_idx = _resize_ref_video_qwen_frames(
                video_frames, source_fps, n, cw, ch
            )
        else:
            # VAE encoding needs the complete aligned RGB sequence. Build it in
            # bounded chunks directly from the source cadence, avoiding a second
            # full-size 24-fps intermediate batch.
            frames = _resize_ref_video_h3_frames(
                video_frames, source_fps, n, cw, ch, chunk_frames=32
            )
            z = vae.encode(frames)
            sample_step = max(1, FPS // 2)
            sample_idx = list(range(0, n, sample_step))
            qwen_frames = frames[sample_idx]
            del frames

        audio_latent = None
        ref_audio_t = 0
        if soundtrack is not None:
            if (
                isinstance(cached_block, dict)
                and str(cached_block.get("kind") or "") == "video_audio"
                and cached_block.get("audio_latent") is not None
                and int(cached_block.get("ref_audio_t", 0) or 0) > 0
            ):
                audio_latent = cached_block.get("audio_latent")
                ref_audio_t = int(cached_block.get("ref_audio_t", 0) or 0)
            else:
                # The official node encodes the entire soundtrack. The Extender is
                # safer: crop it to the effective aligned reference-video duration
                # before Audio-VAE encoding, which also fixes long Load-Video audio.
                soundtrack = _slice_ref_audio(
                    soundtrack,
                    0.0,
                    n / float(FPS),
                    f"ref_video_audio_{slot}",
                    require_full=False,
                )
                if _audio_duration_seconds(soundtrack) + 1e-6 < MIN_REF_AUDIO_SECONDS:
                    raise ValueError(
                        f"MiniMax H3 Extender: ref_video_audio_{slot} is shorter than {MIN_REF_AUDIO_SECONDS:.0f}s after pairing with ref_video_{slot}."
                    )
                audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
            # The soundtrack gets its own <Audio j> label immediately before its video.
            ref_items.append({"type": "audio"})

        ref_items.append(
            {
                "type": "video",
                "data": qwen_frames,
                "timestamps": [i / 2.0 for i in range(len(sample_idx))],
            }
        )
        active_video_slots.append(int(slot))
        ref_blocks.append(
            {
                "kind": "video_audio" if ref_audio_t else "video",
                "latent_t": int(z.shape[2]),
                "latent_h": ch // 16,
                "latent_w": cw // 16,
                "ref_audio_t": int(ref_audio_t),
                "latent": z,
                "audio_latent": audio_latent,
            }
        )

    return ref_items, ref_blocks, active_picture_slots, active_video_slots


_PICTURE_TAG_RE = re.compile(r"<Picture\s+(\d+)>", re.IGNORECASE)
_VIDEO_TAG_RE = re.compile(r"<Video\s+(\d+)>", re.IGNORECASE)


def _remap_numbered_tags(
    prompt: str,
    active_picture_slots,
    active_video_slots,
    active_audio_slots=None,
    audio_native_offset: int = 0,
):
    """Map stable Extender logical slots to H3 contiguous native ordinals.

    Picture/Video slots are stable Extender indices. Standalone Audio slots use
    the same rule per clip: if only ref_audio_2 is selected by <Audio 2>, it is
    packed as the first standalone native audio item and the prompt is remapped
    accordingly. Paired video soundtracks already present in ref_items occupy
    the first native Audio ordinals, hence audio_native_offset.
    """
    picture_map = {
        int(slot): ordinal
        for ordinal, slot in enumerate(active_picture_slots or [], start=1)
    }
    video_map = {
        int(slot): ordinal
        for ordinal, slot in enumerate(active_video_slots or [], start=1)
    }
    audio_map = {
        int(slot): int(audio_native_offset) + ordinal
        for ordinal, slot in enumerate(active_audio_slots or [], start=1)
    }

    def replace_picture(match):
        slot = int(match.group(1))
        if slot < 1 or slot > MAX_IMAGE_REFS:
            return match.group(0)
        ordinal = picture_map.get(slot)
        return f"<Picture {ordinal}>" if ordinal is not None else match.group(0)

    def replace_video(match):
        slot = int(match.group(1))
        if slot < 1 or slot > MAX_VIDEO_REFS:
            return match.group(0)
        ordinal = video_map.get(slot)
        return f"<Video {ordinal}>" if ordinal is not None else match.group(0)

    def replace_audio(match):
        slot = int(match.group(1))
        if slot < 1 or slot > MAX_STANDALONE_AUDIO_REFS:
            return match.group(0)
        ordinal = audio_map.get(slot)
        return f"<Audio {ordinal}>" if ordinal is not None else match.group(0)

    text = _PICTURE_TAG_RE.sub(replace_picture, str(prompt))
    text = _VIDEO_TAG_RE.sub(replace_video, text)
    return _AUDIO_TAG_RE.sub(replace_audio, text)


def _make_ref2va_conditioning(
    clip,
    vae,
    prompt: str,
    width: int,
    height: int,
    frame_count: int,
    ref_items,
    ref_blocks,
    active_picture_slots,
    active_video_slots,
    active_audio_slots=None,
    audio_native_offset: int = 0,
):
    latent = _empty_av_latent(width, height, frame_count)
    resolved_prompt = _remap_numbered_tags(
        prompt,
        active_picture_slots,
        active_video_slots,
        active_audio_slots=active_audio_slots,
        audio_native_offset=audio_native_offset,
    )
    tokens = clip.tokenize(resolved_prompt, minimax_ref_items=ref_items)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if ref_blocks:
        cond = node_helpers.conditioning_set_values(
            cond, {"minimax_refs": ref_blocks}
        )
    return cond, latent



class _BasicGuider(comfy.samplers.CFGGuider):
    def set_conds(self, positive):
        self.inner_set_conds({"positive": positive})


def _sigmas(model, scheduler: str, steps: int, denoise: float):
    steps = max(1, int(steps))
    denoise = float(denoise)
    if denoise <= 0.0:
        return torch.FloatTensor([])
    total_steps = steps
    if denoise < 1.0:
        total_steps = max(steps, int(steps / denoise))
    sigmas = comfy.samplers.calculate_sigmas(
        model.get_model_object("model_sampling"),
        str(scheduler),
        total_steps,
    ).cpu()
    return sigmas[-(steps + 1):]


def _trim_sigmas_by_denoise(sigmas, denoise: float):
    """Keep the last round(nfe * denoise) sigma blocks for external schedules."""
    denoise = float(denoise)
    if sigmas is None:
        return None
    if denoise >= 1.0:
        return sigmas
    if denoise <= 0.0:
        return torch.FloatTensor([])
    nfe = max(1, int(sigmas.shape[-1]) - 1)
    keep = max(1, int(round(nfe * denoise)))
    return sigmas[-(keep + 1) :]


def _coerce_external_sigmas(sigmas):
    """Normalize an optional ComfyUI SIGMAS input; None when disconnected."""
    if sigmas is None:
        return None
    if not torch.is_tensor(sigmas):
        raise ValueError(
            "MiniMax H3 Extender: optional sigmas input must be a SIGMAS tensor."
        )
    if int(sigmas.numel()) < 2:
        raise ValueError(
            "MiniMax H3 Extender: optional sigmas input is empty. Disconnect it "
            "to use steps/scheduler, or connect a valid SIGMAS output."
        )
    return sigmas


def _resolve_sample_sigmas(external_sigmas, denoise: float):
    """Return denoise-trimmed external sigmas, or None to use steps/scheduler."""
    coerced = _coerce_external_sigmas(external_sigmas)
    if coerced is None:
        return None
    return _trim_sigmas_by_denoise(coerced, denoise)


def _sample_h3(
    model,
    conditioning,
    latent,
    seed: int,
    sampler_name: str,
    scheduler: str,
    steps: int,
    denoise: float,
    sigmas=None,
):
    guider = _BasicGuider(model)
    guider.set_conds(conditioning)
    sampler = comfy.samplers.sampler_object(str(sampler_name))
    if sigmas is None:
        if int(steps) < 1:
            raise ValueError("MiniMax H3 Extender: steps must be >= 1.")
        sigmas = _sigmas(model, scheduler, steps, denoise)

    latent_out = latent.copy()
    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        model,
        latent_image,
        latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None),
    )
    latent_out["samples"] = latent_image

    batch_inds = latent_out.get("batch_index", None)
    noise = comfy.sample.prepare_noise(latent_image, int(seed), batch_inds)
    noise_mask = latent_out.get("noise_mask", None)

    x0_output = {}
    callback = latent_preview.prepare_callback(
        model, sigmas.shape[-1] - 1, x0_output
    )
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    samples = guider.sample(
        noise,
        latent_image,
        sampler,
        sigmas,
        denoise_mask=noise_mask,
        callback=callback,
        disable_pbar=disable_pbar,
        seed=int(seed),
    )
    samples = samples.to(comfy.model_management.intermediate_device())

    out = latent_out.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out



def _refine_settings_payload(enabled, scale, steps, denoise, external_sigmas=None):
    enabled = bool(enabled)
    if not enabled:
        return {"enabled": False}
    sig_count = int(external_sigmas.numel()) if torch.is_tensor(external_sigmas) else 0
    sig_signature = ""
    if torch.is_tensor(external_sigmas):
        vals = external_sigmas.detach().float().reshape(-1).cpu().tolist()
        sig_signature = hashlib.sha1(",".join(f"{float(v):.8g}" for v in vals).encode("utf-8")).hexdigest()[:20]
    return {
        "enabled": True,
        "scale": round(float(scale), 6),
        "steps": int(steps),
        "denoise": round(float(denoise), 6),
        "external_sigmas": bool(external_sigmas is not None),
        "sigma_count": sig_count,
        "sigma_signature": sig_signature,
    }


def _refine_settings_changed(manifest, payload):
    previous = manifest.get("refine_mode") if isinstance(manifest, dict) else None
    if previous is None:
        previous = {"enabled": False}
    return dict(previous) != dict(payload)


def _resize_context_latent_spatial(latent, width: int, height: int):
    """Transiently resize a cached refined AV latent for base-resolution Motion Context."""
    video, audio = _streams_from_latent(latent, "samples")
    target_h = int(height) // 16
    target_w = int(width) // 16
    if tuple(video.shape[-2:]) == (target_h, target_w):
        return latent
    resized = torch.nn.functional.interpolate(
        video.float(),
        size=(int(video.shape[2]), target_h, target_w),
        mode="trilinear",
        align_corners=False,
    ).to(dtype=video.dtype, device=video.device)
    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((resized, audio))
    return out


def _refine_progress(owner, clip_index, clip_count, text):
    _send_extender_progress(owner, clip_index, clip_count, "refining", text)


def _release_models_before_refine(clip_model):
    """Offload H3's finished conditioning/decoding models before Refine sampling.

    The Refine conditioning (including references and Motion Context) must be
    complete before this is called. Only unload known H3 VAE / text encoder
    patchers via ComfyUI; never touch the active diffusion model, its clones,
    or arbitrary models that another node might be using.

    This does not force-load H3 or change its DynamicVRAM/INT8 behavior. The
    native sampler still decides how to load H3 for the next pass.
    """
    manager = comfy.model_management
    offload_types = {
        "MiniMaxH3VideoVAE",
        "MiniMaxH3AudioVAE",
        "MiniMaxH3TEModel_",
    }
    # ComfyUI exposes this model inventory and a model-specific unload API.
    # Do nothing on older/incompatible ComfyUI installations.
    if not callable(getattr(manager, "loaded_models", None)) or not callable(
        getattr(manager, "unload_model_and_clones", None)
    ):
        return

    protected = [clip_model]
    get_additional = getattr(clip_model, "get_nested_additional_models", None)
    if callable(get_additional):
        protected.extend(get_additional() or ())
    protected_uuids = {
        uuid for model in protected
        if (uuid := getattr(model, "clone_base_uuid", None)) is not None
    }

    released = []
    released_groups = set()
    for patcher in tuple(manager.loaded_models()):
        name = type(getattr(patcher, "model", None)).__name__
        if name not in offload_types:
            continue
        group = getattr(patcher, "clone_base_uuid", None)
        if group is not None and group in released_groups:
            continue
        if any(patcher is model for model in protected):
            continue
        if group is not None and group in protected_uuids:
            continue
        manager.unload_model_and_clones(patcher, unload_additional_models=False)
        released.append(name)
        if group is not None:
            released_groups.add(group)
    if released:
        _LOG.info("H3 Refine preflight: offloaded via ComfyUI: %s", ", ".join(released))



def _cleanup_full_batch_aimdo_between_clips(generation_mode, clip_index):
    """Mirror ComfyUI's AIMDO per-node cleanup at a Full Batch clip boundary.

    Each clip's decoded VideoVAE/AudioVAE cache is complete before this runs.
    A Full Batch is one node execution, so ComfyUI's normal per-node finally
    does not otherwise run until *all* clips have finished. Do not unload the
    H3 model, touch latent checkpoints or affect Clip by Clip.
    """
    try:
        import comfy.memory_management as memory_management
        if not bool(getattr(memory_management, "aimdo_enabled", False)):
            return
    except ImportError as exc:
        _LOG.warning("H3 Full Batch AIMDO cleanup unavailable: %s", exc)
        return

    # Keep the order of ComfyUI's execution.py per-node AIMDO cleanup.
    # Call each step independently: a version-specific API failure must not
    # corrupt a completed clip or prevent the remaining cleanup operations.
    try:
        import comfy.model_prefetch as model_prefetch
        model_prefetch.cleanup_prefetch_queues()
    except Exception as exc:
        _LOG.warning("H3 Full Batch prefetch cleanup skipped: %s", exc)
    try:
        comfy.model_management.reset_cast_buffers()
    except Exception as exc:
        _LOG.warning("H3 Full Batch cast-buffer cleanup skipped: %s", exc)
    try:
        import comfy_aimdo.model_vbar as model_vbar
        model_vbar.vbars_reset_watermark_limits()
    except Exception as exc:
        _LOG.warning("H3 Full Batch AIMDO watermark reset skipped: %s", exc)
    _LOG.info(
        "H3 Full Batch %s: AIMDO boundary cleanup after clip %d",
        str(generation_mode), int(clip_index) + 1,
    )


def _refine_ref2va_sample(
    *, owner, clip_index, clip_count, sampled, clip_model, clip_text_encoder, vae,
    prompt, frame_count, clip_ref_items, clip_ref_blocks, clip_picture_slots,
    clip_video_slots, selected_audio_slots, audio_native_offset, seed,
    sampler_name, scheduler, refine_scale, refine_steps, refine_denoise,
    external_sigmas, motion=None, previous_refined_proxy=None,
    context_length="22", audio_context_length=0,
):
    """Direct upscale+refine; returns the sole final sample and refine trim."""
    _refine_progress(owner, clip_index, clip_count, f"Latent upscale clip {clip_index + 1}/{clip_count}")
    up_latent, out_w, out_h, first_audio = upscale_for_refine(
        sampled,
        float(refine_scale),
        progress=lambda msg: _refine_progress(owner, clip_index, clip_count, msg),
    )
    refine_positive, _unused = _make_ref2va_conditioning(
        clip_text_encoder, vae, prompt, out_w, out_h, frame_count,
        clip_ref_items, clip_ref_blocks, clip_picture_slots, clip_video_slots,
        active_audio_slots=selected_audio_slots,
        audio_native_offset=audio_native_offset,
    )
    refine_trim = None
    if motion is not None and previous_refined_proxy is not None:
        refine_positive, refine_trim, _, _, _ = motion.apply(
            refine_positive, up_latent, previous_refined_proxy,
            str(context_length), int(audio_context_length),
        )
    _refine_progress(owner, clip_index, clip_count, f"Refining clip {clip_index + 1}/{clip_count}")
    # Manual SIGMAS define the complete sampling schedule for this model,
    # including the Refine pass (e.g. Pika H3 Flex: 6 steps / 7 sigmas).
    # Do not trim them by the separate Refine denoise setting.
    # With no external SIGMAS, _sample_h3 still uses refine_steps/denoise.
    refine_sigmas = _coerce_external_sigmas(external_sigmas)
    _release_models_before_refine(clip_model)
    refined = _sample_h3(
        clip_model, refine_positive, up_latent, seed, sampler_name, scheduler,
        int(refine_steps), float(refine_denoise), sigmas=refine_sigmas,
    )
    refined = preserve_first_pass_audio(refined, first_audio)
    return refined, refine_trim, out_w, out_h


def _refine_fl2va_sample(
    *, owner, clip_index, clip_count, sampled, clip_model, clip_text_encoder, vae,
    prompt, frame_count, first_frame, last_frame, guide_frames, seed,
    sampler_name, scheduler, refine_scale, refine_steps, refine_denoise, external_sigmas,
):
    _refine_progress(owner, clip_index, clip_count, f"Latent upscale clip {clip_index + 1}/{clip_count}")
    up_latent, out_w, out_h, first_audio = upscale_for_refine(
        sampled,
        float(refine_scale),
        progress=lambda msg: _refine_progress(owner, clip_index, clip_count, msg),
    )
    refine_positive, _ = make_fl2va_conditioning(
        clip_text_encoder, vae, prompt, out_w, out_h, frame_count,
        first_frame=first_frame, last_frame=last_frame, guide_frames=guide_frames,
    )
    # Manual SIGMAS define the complete sampling schedule for this model,
    # including the Refine pass (e.g. Pika H3 Flex: 6 steps / 7 sigmas).
    # Do not trim them by the separate Refine denoise setting.
    # With no external SIGMAS, _sample_h3 still uses refine_steps/denoise.
    refine_sigmas = _coerce_external_sigmas(external_sigmas)
    _refine_progress(owner, clip_index, clip_count, f"Refining clip {clip_index + 1}/{clip_count}")
    _release_models_before_refine(clip_model)
    refined = _sample_h3(
        clip_model, refine_positive, up_latent, seed, sampler_name, scheduler,
        int(refine_steps), float(refine_denoise), sigmas=refine_sigmas,
    )
    return preserve_first_pass_audio(refined, first_audio), out_w, out_h


def _normalize_color_adjustment(value=None):
    raw = value if isinstance(value, dict) else {}

    def _v(name, default=100.0, low=0.0, high=200.0):
        try:
            x = float(raw.get(name, default))
        except Exception:
            x = float(default)
        return max(float(low), min(float(high), x))

    return {
        "saturation": _v("saturation", 100.0, 0.0, 200.0),
        "contrast": _v("contrast", 100.0, 50.0, 150.0),
        "brightness": _v("brightness", 100.0, 50.0, 150.0),
    }


def _normalize_clip_lora(value=None):
    raw = value if isinstance(value, dict) else {}
    name = str(raw.get("name") or "").strip()

    # v14.77 stored `strength_model`; keep accepting it when loading a project
    # created with that test build. Per-clip H3 LoRAs are model-only: the text
    # encoder is deliberately left untouched.
    candidate = raw.get("strength", raw.get("strength_model", 1.0))
    try:
        strength = float(candidate)
    except Exception:
        strength = 1.0
    if not math.isfinite(strength):
        strength = 1.0

    return {
        "name": name,
        "strength": max(-100.0, min(100.0, strength)),
    }


def _normalize_clip_loras(value=None, legacy=None):
    """Normalize the ordered model-only LoRA stack stored on one clip card.

    v14.79 stores `loras: [...]`. v14.77/v14.78 stored one `lora` object, which
    is migrated automatically when loading those test-project states.
    Empty entries are discarded; the UI owns the trailing empty autogrow row.
    """
    raw_items = value if isinstance(value, list) else []
    if not raw_items and isinstance(legacy, dict):
        raw_items = [legacy]

    out = []
    for raw in raw_items:
        cfg = _normalize_clip_lora(raw)
        if cfg["name"]:
            out.append(cfg)
    return out


def _apply_per_clip_loras(owner, model, clip, lora_cfgs, clip_index):
    """Apply an ordered stack of card-local, model-only LoRAs.

    Every card starts from the incoming MODEL. LoRAs selected on that card are
    then patched one after another using ComfyUI's native loader path. The text
    encoder is intentionally untouched, and the patched model is returned only
    for this card so local LoRA state cannot leak into following clips.
    """
    cfgs = _normalize_clip_loras(lora_cfgs)
    if not cfgs:
        return model, clip

    patched_model = model
    for lora_index, cfg in enumerate(cfgs, start=1):
        name = cfg["name"]
        strength = float(cfg["strength"])
        if abs(strength) < 1e-12:
            continue

        try:
            lora_path = folder_paths.get_full_path_or_raise("loras", name)
        except Exception as exc:
            raise ValueError(
                f"MiniMax H3 Extender: LoRA {name!r} selected for clip {int(clip_index) + 1} "
                f"(slot {lora_index}) was not found in ComfyUI's LoRA folders."
            ) from exc

        # Keep the native loader's lightweight single-payload cache semantics.
        # This deliberately avoids retaining an unbounded collection of large
        # LoRA tensors in CPU RAM. Multiple LoRAs are still applied in order.
        loaded = getattr(owner, "_h3_loaded_lora", None)
        lora = None
        lora_metadata = None
        if isinstance(loaded, tuple) and len(loaded) >= 2 and loaded[0] == lora_path:
            lora = loaded[1]
            lora_metadata = loaded[2] if len(loaded) > 2 else None

        if lora is None:
            try:
                lora, lora_metadata = comfy.utils.load_torch_file(
                    lora_path, safe_load=True, return_metadata=True
                )
            except TypeError:
                # Compatibility with older ComfyUI builds lacking return_metadata.
                lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
                lora_metadata = None
            owner._h3_loaded_lora = (lora_path, lora, lora_metadata)

        try:
            try:
                patched_model, _ = comfy.sd.load_lora_for_models(
                    patched_model,
                    None,
                    lora,
                    strength,
                    0.0,
                    lora_metadata=lora_metadata,
                )
            except TypeError:
                # Compatibility with older signatures before LoRA metadata support.
                patched_model, _ = comfy.sd.load_lora_for_models(
                    patched_model, None, lora, strength, 0.0
                )
        except Exception as exc:
            raise RuntimeError(
                f"MiniMax H3 Extender: failed to apply LoRA {name!r} to clip "
                f"{int(clip_index) + 1} (slot {lora_index}): {exc}"
            ) from exc

    return patched_model, clip


def _default_clip(index: int = 0):
    return {
        "id": f"clip_{index + 1}",
        "name": "",
        "prompt": "",
        "seed": int(secrets.randbelow(DEFAULT_SEED_MAX)),
        "seed_mode": "randomize",
        "duration": DEFAULT_DURATION,
        "validated": False,
        "color_adjustment": _normalize_color_adjustment(),
        "loras": [],
        "local_refs": _normalize_local_refs(None),
        "first_frame": None,
        "last_frame": None,
        "guides": [],
        "first_source": "manual",
    }



def _normalize_fl2va_guides(raw_guides, legacy_frame=None, legacy_idx=0):
    guides = []
    source = raw_guides if isinstance(raw_guides, list) else None
    if source is None:
        legacy = _normalize_ref_descriptor(legacy_frame)
        if legacy is not None:
            source = [{"frame": legacy, "frame_idx": legacy_idx}]
        else:
            source = []

    for raw in source[:MAX_FL2VA_GUIDES]:
        raw = raw if isinstance(raw, dict) else {}
        frame = _normalize_ref_descriptor(raw.get("frame", raw.get("guide_frame")))
        if frame is None:
            continue
        try:
            frame_idx = int(raw.get("frame_idx", raw.get("guide_frame_idx", 0)) or 0)
        except Exception:
            frame_idx = 0
        guides.append({
            "frame": frame,
            "frame_idx": max(-9999, min(9999, frame_idx)),
        })
    return guides

def _parse_clips_json(value: str, generation_mode="ref2va", motion_context=True):
    try:
        payload = json.loads(value or "{}")
    except Exception as exc:
        raise ValueError(f"MiniMax H3 Extender: invalid clips JSON: {exc}") from exc

    if isinstance(payload, list):
        clips = payload
    elif isinstance(payload, dict):
        clips = payload.get("clips", [])
    else:
        clips = []

    if not clips:
        clips = [_default_clip(0)]
    if len(clips) > MAX_CLIPS:
        raise ValueError(
            f"MiniMax H3 Extender: {len(clips)} clips requested; max is {MAX_CLIPS}."
        )

    out = []
    for i, raw in enumerate(clips):
        raw = raw if isinstance(raw, dict) else {}
        try:
            seed = int(raw.get("seed", 0))
        except Exception:
            seed = 0
        seed = max(0, min(DEFAULT_SEED_MAX, seed))

        try:
            duration = float(raw.get("duration", DEFAULT_DURATION))
        except Exception:
            duration = DEFAULT_DURATION
        duration = max(0.25, min(150.0, duration))

        seed_mode = str(raw.get("seed_mode", "randomize"))
        if seed_mode not in {"randomize", "fixed", "increment", "decrement"}:
            seed_mode = "randomize"

        out.append(
            {
                "id": str(raw.get("id") or f"clip_{i + 1}"),
                "name": str(raw.get("name", "")),
                "prompt": str(raw.get("prompt", "")),
                "seed": seed,
                "seed_mode": seed_mode,
                "duration": duration,
                "validated": bool(raw.get("validated", False)),
                "color_adjustment": _normalize_color_adjustment(raw.get("color_adjustment")),
                "loras": _normalize_clip_loras(raw.get("loras"), legacy=raw.get("lora")),
                "local_refs": _normalize_local_refs(raw.get("local_refs")),
                "first_frame": _normalize_ref_descriptor(raw.get("first_frame")),
                "last_frame": _normalize_ref_descriptor(raw.get("last_frame")),
                "guides": _normalize_fl2va_guides(
                    raw.get("guides"),
                    legacy_frame=raw.get("guide_frame"),
                    legacy_idx=raw.get("guide_frame_idx", 0),
                ),
                "first_source": (
                    "previous_clip"
                    if str(raw.get("first_source") or "manual").lower().strip() == "previous_clip" and i > 0
                    else "manual"
                ),
            }
        )

    # Ref2VA + Motion Context is causal, so validation must remain a continuous
    # prefix. FL2VA plans are independent and deliberately keep per-card
    # validation without forcing downstream cards open.
    if _normalize_generation_mode(generation_mode) == "ref2va" and bool(motion_context):
        found_open = False
        for clip in out:
            if found_open:
                clip["validated"] = False
            elif not clip["validated"]:
                found_open = True

    return out


def _prompt_pack_signature_from_state(value):
    if isinstance(value, dict):
        payload = value
    else:
        try:
            payload = json.loads(str(value or "{}"))
        except Exception:
            payload = {}
    if not isinstance(payload, dict):
        return ""
    signature = str(payload.get("prompt_pack_signature") or "").lower().strip()
    if len(signature) != 64 or any(ch not in "0123456789abcdef" for ch in signature):
        return ""
    return signature


def _state_json(
    clips,
    prompt_pack_signature="",
    generation_mode=None,
    motion_context=None,
    continue_existing_video=None,
    continue_video_resize=None,
):
    payload = {"version": 2, "clips": clips}
    if generation_mode is not None:
        payload["generation_mode"] = _normalize_generation_mode(generation_mode)
    if motion_context is not None:
        payload["motion_context"] = bool(motion_context)
    source = _normalize_media_descriptor(continue_existing_video, "video")
    if source is not None:
        source["version"] = int(CONTINUE_VIDEO_VERSION)
        payload["continue_existing_video"] = source
    if isinstance(continue_video_resize, dict):
        resize = _continue_resize_from_state({"continue_video_resize": continue_video_resize})
        payload["continue_video_resize"] = resize
    signature = str(prompt_pack_signature or "").lower().strip()
    if len(signature) == 64 and all(ch in "0123456789abcdef" for ch in signature):
        payload["prompt_pack_signature"] = signature
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _normalize_external_prompt_pack(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("MiniMax H3 Extender: external prompt pack is invalid.")

    prompts_raw = value.get("prompts")
    if not isinstance(prompts_raw, (list, tuple)):
        raise ValueError("MiniMax H3 Extender: external prompt pack has no prompt list.")

    prompts = []
    for raw in list(prompts_raw)[:MAX_PROMPTS]:
        text = "" if raw is None else str(raw)
        if not text.strip():
            continue
        prompts.append(text)

    if not prompts:
        raise ValueError("MiniMax H3 Extender: external prompt pack contains no prompts.")

    signature = _prompt_pack_signature(prompts)
    return {
        "type": PROMPT_PACK_TYPE,
        "version": int(value.get("version", 1) or 1),
        "source": str(value.get("source") or "External prompt pack"),
        "count": len(prompts),
        "prompts": prompts,
        "signature": signature,
    }


def _sync_clips_from_prompt_pack(clips, pack, stored_signature=""):
    """Import a changed pack into normal clip prompts and sync card count.

    A pack is an import source, not a second runtime prompt path. Once imported,
    the textarea prompt remains authoritative and can be edited normally. The
    same connected pack is therefore not copied again unless its content changes
    or the user changes the number of Extender cards while it is connected.
    """
    if pack is None:
        return clips, str(stored_signature or ""), False, False

    prompts = list(pack.get("prompts") or [])
    desired_count = len(prompts)
    signature = str(pack.get("signature") or "")
    count_changed = len(clips) != desired_count
    content_changed = signature != str(stored_signature or "")
    should_import = bool(count_changed or content_changed)

    if not should_import:
        return clips, signature, False, False

    synced = [dict(c) for c in list(clips)[:desired_count]]
    while len(synced) < desired_count:
        synced.append(_default_clip(len(synced)))

    for index, prompt in enumerate(prompts):
        synced[index]["prompt"] = str(prompt)

    return synced, signature, True, count_changed


def _manifest_for_extender(owner_id, fps=24.0):
    return _manifest_for_first(f"extender_{owner_id}", fps)


def _literal_prompt_value(value, default):
    # Connected inputs are represented as [node_id, output_index]. Export
    # profile widgets are normally literals; fall back safely if someone wires
    # an external primitive into one of them.
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return default
    return default if value is None else value


def _final_decode_profile_from_prompt(prompt, extender_node_id):
    """Read the connected Final Decode video profile before Full Batch starts.

    ComfyUI executes the Extender upstream of Final Decode, so these settings
    are not normal inputs of the Extender. The hidden PROMPT graph contains the
    already-queued downstream node and lets us pin its literal codec/CRF/preset
    before the first decoded clip is encoded.
    """
    defaults = normalize_full_batch_export_profile()
    graph = prompt if isinstance(prompt, dict) else {}
    candidates = []
    direct = []
    owner = str(extender_node_id)
    for node_id, node in graph.items():
        if not isinstance(node, dict):
            continue
        if str(node.get("class_type") or "") != "MiniMaxH3MotionContextDiskFinalDecode":
            continue
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        candidates.append(inputs)
        cache_link = inputs.get("cache")
        if (
            isinstance(cache_link, (list, tuple))
            and len(cache_link) >= 1
            and str(cache_link[0]) == owner
        ):
            direct.append(inputs)

    source = direct[0] if direct else (candidates[0] if len(candidates) == 1 else None)
    if source is None:
        return defaults
    return normalize_full_batch_export_profile({
        "codec": _literal_prompt_value(source.get("codec"), defaults["codec"]),
        "crf": _literal_prompt_value(source.get("crf"), defaults["crf"]),
        "preset": _literal_prompt_value(source.get("preset"), defaults["preset"]),
    })


def _pin_full_batch_export_profile(manifest_path, manifest, run_mode, requested_profile):
    """Resolve the video profile that the upcoming Full Batch should use.

    - fresh Full Batch: adopt the currently queued Final Decode codec/CRF/preset;
    - resumed/interrupted Full Batch: keep the profile already pinned in the
      checkpoint so the remaining clips stay consistent with the cached prefix.
    """
    if str(run_mode) != "full_batch":
        return manifest, None
    requested = normalize_full_batch_export_profile(requested_profile)
    return _resolve_full_batch_export_profile(
        manifest_path, manifest, requested, context="H3 Extender"
    )


def _batch_checkpoint_active(manifest):
    manifest = manifest if isinstance(manifest, dict) else {}
    return bool(manifest.get("batch_in_progress", False) or manifest.get("batch_interrupted", False))


def _begin_batch_checkpoint(manifest_path, manifest, run_mode):
    """Start one Full-Batch transaction and report whether it is resumable.

    A successful normal Full Batch clears this transient state before returning.
    A cooperative stop, ComfyUI Kill, Python exception or process crash leaves the
    already-written ``computed`` segment markers on disk, allowing the next Full
    Batch execution to walk them without sampling again.
    """
    manifest = dict(manifest or {})
    resume = bool(str(run_mode) == "full_batch" and _batch_checkpoint_active(manifest))
    segments = [dict(x) for x in manifest.get("segments", [])]

    if str(run_mode) == "full_batch":
        manifest["batch_in_progress"] = True
        manifest["batch_interrupted"] = False
        manifest.pop("batch_snapshot_count", None)
        manifest.pop("batch_total_clips", None)
        manifest["batch_started_at"] = time.time()
    else:
        # Switching to Clip-by-Clip deliberately leaves the historical execution
        # model. Any stale Full-Batch checkpoint markers must not alter its normal
        # candidate/reroll semantics.
        changed = False
        for desc in segments:
            if "computed" in desc:
                desc.pop("computed", None)
                changed = True
        manifest["segments"] = segments
        for key in (
            "batch_in_progress",
            "batch_interrupted",
            "batch_snapshot_count",
            "batch_total_clips",
            "batch_started_at",
        ):
            if key in manifest:
                manifest.pop(key, None)
                changed = True
        if not changed:
            return manifest, False

    manifest["updated_at"] = time.time()
    _write_json_atomic(manifest_path, manifest)
    return manifest, resume


def _finish_batch_checkpoint(manifest_path, manifest):
    """Clear resumable markers after a complete, non-interrupted Full Batch."""
    manifest = dict(manifest or {})
    segments = [dict(x) for x in manifest.get("segments", [])]
    for desc in segments:
        desc.pop("computed", None)
    manifest["segments"] = segments
    for key in (
        "batch_in_progress",
        "batch_interrupted",
        "batch_snapshot_count",
        "batch_total_clips",
        "batch_started_at",
    ):
        manifest.pop(key, None)
    manifest["updated_at"] = time.time()
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _interrupt_batch_checkpoint(manifest_path, manifest, snapshot_count, total_clips):
    """Commit the current Full-Batch prefix as a resumable user checkpoint."""
    manifest = dict(manifest or {})
    manifest["batch_in_progress"] = False
    manifest["batch_interrupted"] = True
    manifest["batch_snapshot_count"] = max(0, int(snapshot_count))
    manifest["batch_total_clips"] = max(0, int(total_clips))
    manifest["updated_at"] = time.time()
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _ref2va_computed_indices(manifest):
    return [
        i for i, desc in enumerate((manifest or {}).get("segments", []))
        if bool(desc.get("computed", False)) and not bool(desc.get("validated", False))
    ]


def _fl2va_computed_ids(manifest):
    return [
        str(desc.get("clip_id")) for desc in (manifest or {}).get("segments", [])
        if str(desc.get("clip_id") or "")
        and bool(desc.get("computed", False))
        and not bool(desc.get("validated", False))
    ]



EXTENDER_PROGRESS_EVENT = "h3_extender_progress"
EXTENDER_PROMPT_PACK_EVENT = "h3_extender_prompt_pack_import"
EXTENDER_REF_PACK_EVENT = "h3_extender_ref_pack_import"


def _send_extender_prompt_pack_import(node_id, clips_json, prompt_count, source=""):
    try:
        server = PromptServer.instance
        if server is None:
            return
        server.send_sync(
            EXTENDER_PROMPT_PACK_EVENT,
            {
                "node": str(node_id),
                "clips_json": str(clips_json),
                "prompt_count": int(prompt_count),
                "source": str(source or "External prompt pack"),
            },
            getattr(server, "client_id", None),
        )
    except Exception:
        # Prompt import UI feedback must never be able to break generation.
        pass


def _send_extender_ref_pack_import(node_id, refs_json, imported_slots, ref_count, source="", skipped_slots=None):
    try:
        server = PromptServer.instance
        if server is None:
            return
        server.send_sync(
            EXTENDER_REF_PACK_EVENT,
            {
                "node": str(node_id),
                "refs_json": str(refs_json),
                "imported_slots": [int(i) for i in imported_slots or []],
                "skipped_slots": [int(i) for i in skipped_slots or []],
                "ref_count": int(ref_count),
                "source": str(source or "External reference pack"),
            },
            getattr(server, "client_id", None),
        )
    except Exception:
        # Reference import UI feedback must never be able to break generation.
        pass


def _send_extender_progress(
    node_id,
    clip_index,
    clip_count,
    phase,
    message="",
):
    """
    Send a tiny live UI event while the single Extender node is still running.

    clip_index is 0-based internally. Use -1 to clear the active card.
    """
    try:
        server = PromptServer.instance
        if server is None:
            return
        payload = {
            "node": str(node_id),
            "clip_index": int(clip_index),
            "clip_count": int(clip_count),
            "phase": str(phase),
            "message": str(message),
        }
        # Target the currently connected execution client when available.
        server.send_sync(
            EXTENDER_PROGRESS_EVENT,
            payload,
            getattr(server, "client_id", None),
        )
    except Exception:
        # Progress UI must never be able to break generation.
        pass


def _project_now_iso():
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def _project_filename(value):
    stem = _safe_name(Path(str(value or "MiniMax_H3_Project")).stem)
    return f"{stem}.ext"


def _project_temp_root():
    root = _ensure_cache_root() / "_projects"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _cleanup_project_downloads():
    now = time.time()
    stale = []
    for token, info in list(_PROJECT_DOWNLOADS.items()):
        if now - float(info.get("created_at", 0.0)) > PROJECT_DOWNLOAD_TTL_SECONDS:
            stale.append((token, info))
    for token, info in stale:
        _PROJECT_DOWNLOADS.pop(token, None)
        try:
            Path(info.get("path", "")).unlink(missing_ok=True)
        except Exception:
            pass
    # Also clean abandoned downloads left by a previous ComfyUI process where
    # the in-memory token table no longer exists.
    try:
        for path in _project_temp_root().glob("download_*.ext"):
            if now - float(path.stat().st_mtime) > PROJECT_DOWNLOAD_TTL_SECONDS:
                path.unlink(missing_ok=True)
    except Exception:
        pass


def _generation_mode_from_project_payload(project_payload):
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    if not isinstance(extender, dict):
        return "ref2va"
    value = extender.get("generation_mode")
    if value is None:
        settings = extender.get("settings", {})
        if isinstance(settings, dict):
            value = settings.get("generation_mode")
    # Backward compatibility: every project created before FL2VA existed is Ref2VA.
    return _normalize_generation_mode(value or "ref2va")


def _motion_context_from_project_payload(project_payload):
    """Return the saved Ref2VA Motion Context toggle (True for old projects)."""
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    if not isinstance(extender, dict):
        return True
    value = extender.get("motion_context")
    if value is None:
        settings = extender.get("settings", {})
        if isinstance(settings, dict):
            value = settings.get("motion_context")
    return True if value is None else bool(value)


def _project_cache_owner_id(owner_id, generation_mode="ref2va", motion_context=True):
    mode = _normalize_generation_mode(generation_mode)
    if mode == "fl2va":
        return _fl2va_cache_owner_id(owner_id)
    if not bool(motion_context):
        return _ref2va_independent_cache_owner_id(owner_id)
    return f"extender_{_safe_name(owner_id)}"


def _causal_lineage_from_project_payload(project_payload):
    """Read the last known causal Ref2VA clip-id order from clips_json.

    v2.7 stores this frontend-only lineage so a v2.6.x positional cache can be
    made safe after the user temporarily switches to independent Ref2VA and
    inserts/deletes cards before ever executing Motion Context again.
    """
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    raw = extender.get("clips_json") if isinstance(extender, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        payload = json.loads(raw)
    except Exception:
        return []
    if not isinstance(payload, dict):
        return []
    lineage = payload.get("causal_lineage")
    if not isinstance(lineage, list):
        return []
    return [str(value) for value in lineage if str(value)]


def _prompt_pack_signature_from_project_payload(project_payload):
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    raw = extender.get("clips_json")
    if not isinstance(raw, str) or not raw.strip():
        settings = extender.get("settings", {}) if isinstance(extender, dict) else {}
        raw = settings.get("clips_json") if isinstance(settings, dict) else None
    return _prompt_pack_signature_from_state(raw)


def _continue_video_from_project_payload(project_payload):
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    raw = extender.get("clips_json") if isinstance(extender, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        settings = extender.get("settings", {}) if isinstance(extender, dict) else {}
        raw = settings.get("clips_json") if isinstance(settings, dict) else None
    return _continue_video_from_state(raw)


def _continue_resize_from_project_payload(project_payload):
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    raw = extender.get("clips_json") if isinstance(extender, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        settings = extender.get("settings", {}) if isinstance(extender, dict) else {}
        raw = settings.get("clips_json") if isinstance(settings, dict) else None
    return _continue_resize_from_state(raw)


def _clips_from_project_payload(project_payload):
    extender = project_payload.get("extender", {}) if isinstance(project_payload, dict) else {}
    generation_mode = _generation_mode_from_project_payload(project_payload)
    raw = extender.get("clips_json")
    if not isinstance(raw, str) or not raw.strip():
        settings = extender.get("settings", {}) if isinstance(extender, dict) else {}
        raw = settings.get("clips_json") if isinstance(settings, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        clips = extender.get("clips") if isinstance(extender, dict) else None
        if isinstance(clips, list):
            raw = json.dumps({"version": 1, "clips": clips}, ensure_ascii=False)
    if not isinstance(raw, str) or not raw.strip():
        raw = _state_json([_default_clip(0)])
    return _parse_clips_json(raw, generation_mode, _motion_context_from_project_payload(project_payload))


def _write_clips_to_project_payload(project_payload, clips, generation_mode=None):
    mode = _normalize_generation_mode(generation_mode or _generation_mode_from_project_payload(project_payload))
    motion_context = _motion_context_from_project_payload(project_payload)
    signature = _prompt_pack_signature_from_project_payload(project_payload)
    project_continue_video = _continue_video_from_project_payload(project_payload)
    raw = _state_json(
        clips, signature, mode, motion_context=motion_context,
        continue_existing_video=project_continue_video,
        continue_video_resize=(
            _continue_resize_from_project_payload(project_payload)
            if project_continue_video is not None
            else None
        ),
    )
    extender = project_payload.setdefault("extender", {})
    extender["generation_mode"] = mode
    extender["motion_context"] = bool(motion_context)
    extender["clips_json"] = raw
    extender["clips"] = copy.deepcopy(clips)
    settings = extender.setdefault("settings", {})
    if isinstance(settings, dict):
        settings["generation_mode"] = mode
        settings["motion_context"] = bool(motion_context)
        settings["clips_json"] = raw
    return raw


def _fl2va_frame_entries(project_payload):
    if _generation_mode_from_project_payload(project_payload) != "fl2va":
        return []
    clips = _clips_from_project_payload(project_payload)
    entries = []
    for index, cfg in enumerate(clips, start=1):
        for kind in ("first", "last"):
            ref = cfg.get(f"{kind}_frame")
            if isinstance(ref, dict) and _ref_id_is_safe(ref.get("id")):
                entries.append((index, kind, ref))
        for guide_index, guide in enumerate(cfg.get("guides") or [], start=1):
            ref = guide.get("frame") if isinstance(guide, dict) else None
            if isinstance(ref, dict) and _ref_id_is_safe(ref.get("id")):
                entries.append((index, f"guide_{guide_index}", ref))
    return entries


def _local_ref_assets_from_clips(clips):
    image_refs = {}
    media_refs = {}
    for cfg in clips or []:
        local = _normalize_local_refs(cfg.get("local_refs"))
        for item in local.get("images", []):
            ref = item.get("ref") if isinstance(item, dict) else None
            if not isinstance(ref, dict):
                continue
            for ref_id in (ref.get("id"), ref.get("source_id")):
                if _ref_id_is_safe(ref_id):
                    image_refs[str(ref_id)] = ref
        for key in ("videos", "audios"):
            for item in local.get(key, []):
                media = item.get("media") if isinstance(item, dict) else None
                media = _normalize_media_descriptor(media, "video" if key == "videos" else "audio")
                if media is not None:
                    media_refs[media["id"]] = media
    return image_refs, media_refs


def _project_cache_snapshot(owner_id, project_payload):
    """Return a coherent, immutable manifest snapshot and byte limit.

    The .h3cache is append-only for a live tail. We snapshot the atomically-written
    manifest first, then copy only through the last referenced segment_end. If a
    generation starts concurrently, extra bytes appended after that boundary are
    intentionally excluded from the project.
    """
    generation_mode = _generation_mode_from_project_payload(project_payload)
    motion_context = _motion_context_from_project_payload(project_payload)
    random_access = generation_mode == "fl2va" or (generation_mode == "ref2va" and not motion_context)
    cache_owner = _project_cache_owner_id(owner_id, generation_mode, motion_context)
    data_path, manifest_path = _chain_paths(cache_owner)
    if not data_path.exists() or not manifest_path.exists():
        return None

    manifest = _load_manifest_from_paths(data_path, manifest_path)
    if manifest is None:
        return None
    manifest = copy.deepcopy(manifest)
    segments = [dict(x) for x in manifest.get("segments", [])]

    # The UI state is the authority for explicit validation. Persist it into the
    # project snapshot without mutating the user's live cache manifest.
    try:
        clips = _clips_from_project_payload(project_payload)
    except Exception:
        clips = []
    if random_access:
        order_by_id = {str(c.get("id")): i for i, c in enumerate(clips)}
        valid_by_id = {str(c.get("id")): bool(c.get("validated", False)) for c in clips}
        segments = [
            desc for desc in segments
            if str(desc.get("clip_id") or "") in order_by_id
        ]
        segments.sort(key=lambda x: order_by_id[str(x.get("clip_id"))])
        for i, desc in enumerate(segments):
            desc["index"] = i
            desc["trim_frames"] = 0
            desc["validated"] = bool(valid_by_id.get(str(desc.get("clip_id") or ""), False))
        manifest["final_frame_count"] = _final_frame_count(segments)
    else:
        # Classic Ref2VA is positional/causal. If the card order was edited while
        # independent Ref2VA was active, only the unchanged clip-id prefix can be
        # safely packaged from the old causal cache. Older manifests without this
        # metadata fall back to the frontend causal lineage stored in clips_json.
        lineage = [str(x) for x in list(manifest.get("extender_clip_ids") or []) if str(x)]
        if not lineage:
            # Migration fallback for a causal cache created by v2.6.x: the
            # frontend keeps the pre-edit causal order in clips_json even while
            # independent Ref2VA is active. Use it when the old manifest cannot
            # identify its positional segments itself.
            lineage = _causal_lineage_from_project_payload(project_payload)
        if lineage:
            current_ids = [str(c.get("id") or "") for c in clips]
            common = 0
            while common < len(lineage) and common < len(current_ids) and lineage[common] == current_ids[common]:
                common += 1
            safe_count = min(common, len(segments))
            segments = segments[:safe_count]
            manifest["extender_clip_ids"] = lineage[:safe_count]
            manifest["final_frame_count"] = _final_frame_count(segments)
        for i, desc in enumerate(segments):
            desc["validated"] = bool(i < len(clips) and clips[i].get("validated", False))
    manifest["segments"] = segments

    if segments:
        # FL2VA random-access replacement is append-only, so the logically last
        # card is not necessarily the latest blob in the file. Snapshot through
        # the largest referenced end offset.
        data_limit = max(int(x.get("segment_end", 0) or 0) for x in segments)
    else:
        data_limit = int(_DATA_START)
    if data_limit < int(_DATA_START):
        raise ValueError("MiniMax H3 Extender Project: invalid cache byte boundary.")
    if int(data_path.stat().st_size) < data_limit:
        raise IOError("MiniMax H3 Extender Project: cache changed while snapshotting; retry Save Project.")

    audio_path = _decoded_audio_cache_path(data_path)
    audio_limit = _decoded_audio_cache_end(segments)
    has_audio_cache = any(
        isinstance(desc.get("decoded_audio"), dict)
        and desc["decoded_audio"].get("storage") == "audio_cache"
        for desc in segments
    )
    if has_audio_cache:
        if not audio_path.exists():
            raise FileNotFoundError(
                "MiniMax H3 Extender Project: decoded audio cache is missing."
            )
        if int(audio_path.stat().st_size) < int(audio_limit):
            raise IOError(
                "MiniMax H3 Extender Project: decoded audio cache changed while snapshotting; retry Save Project."
            )
    else:
        audio_limit = 0

    # Save the exact full preview currently shown by the connected Final Decode
    # when it is known to match this cache snapshot.  Ref2VA Full Batch publishes
    # its neutral preview to ComfyUI temp but historically did not maintain
    # chain.preview.mp4, so portable projects could contain all latents/audio yet
    # have no decoded video that can be restored without running VideoVAE again.
    #
    # The browser only supplies the Final Decode id + the clip/frame counts it
    # actually displayed.  The backend resolves the preview path itself and uses
    # it only when those counts exactly match the manifest snapshot, preventing a
    # stale preview from another render/project being embedded accidentally.
    preview_path = _decoded_preview_cache_path(data_path)
    preview_is_full = False
    final_meta = project_payload.get("final_decode")
    if isinstance(final_meta, dict):
        preview_meta = final_meta.get("preview")
        final_id = str(final_meta.get("node_id") or "").strip()
        if final_id and isinstance(preview_meta, dict) and bool(preview_meta.get("available", False)):
            try:
                shown_clips = int(preview_meta.get("clip_count", 0) or 0)
                shown_frames = int(preview_meta.get("frame_count", 0) or 0)
            except Exception:
                shown_clips = 0
                shown_frames = 0
            source_meta = manifest.get("source_video") if isinstance(manifest.get("source_video"), dict) else None
            source_frames = int(source_meta.get("frame_count", 0) or 0) if source_meta is not None else 0
            if source_frames <= 0 and source_meta is not None:
                source_frames = int(round(float(source_meta.get("duration", 0.0) or 0.0) * float(FPS)))
            expected_frames = int(manifest.get("final_frame_count", 0) or 0) + max(0, int(source_frames))
            if shown_clips == len(segments) and shown_frames == expected_frames and shown_frames > 0:
                candidate = _latest_preview_temp_path(final_id)
                if candidate is not None and candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
                    preview_path = candidate
                    preview_is_full = True

    if preview_is_full:
        # This is a snapshot-only manifest mutation; the live cache is untouched.
        # It tells the loader that cache/chain.preview.mp4 represents the complete
        # current timeline, including an unvalidated Clip-by-Clip tail candidate.
        manifest["preview_committed_count"] = int(len(segments))
        manifest["preview_audio_mode"] = PREVIEW_AUDIO_MODE
        manifest["preview_portable_full"] = True
    else:
        manifest.pop("preview_portable_full", None)

    return {
        "data_path": data_path,
        "manifest_path": manifest_path,
        "audio_path": audio_path,
        "preview_path": preview_path,
        "preview_is_full": bool(preview_is_full),
        "manifest": manifest,
        "data_limit": data_limit,
        "audio_limit": int(audio_limit),
    }


def _zip_write_prefix(zf, arcname, source_path, byte_limit):
    source_path = Path(source_path)
    remaining = int(byte_limit)
    info = zipfile.ZipInfo(str(arcname))
    info.compress_type = zipfile.ZIP_STORED
    info.date_time = time.localtime(source_path.stat().st_mtime)[:6]
    with open(source_path, "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
        while remaining > 0:
            chunk = src.read(min(PROJECT_COPY_CHUNK, remaining))
            if not chunk:
                raise IOError(
                    f"MiniMax H3 Extender Project: source cache ended {remaining} byte(s) early."
                )
            dst.write(chunk)
            remaining -= len(chunk)


def _restore_project_generation_seeds(project_payload, manifest):
    """Update only the portable project's active cards, never live/queued inputs.

    Missing seed metadata in legacy caches is deliberately not guessed. Stable
    clip ids prevent reordered or deleted cards from inheriting another seed.
    """
    seeds = {}
    for desc in (manifest or {}).get("segments", []):
        seed = desc.get("generation_seed")
        clip_id = desc.get("clip_id")
        if clip_id and type(seed) is int and 0 <= seed <= DEFAULT_SEED_MAX:
            seeds[str(clip_id)] = seed
    if not seeds:
        return
    mode = _generation_mode_from_project_payload(project_payload)
    extender = project_payload.get("extender", {})

    def update_cards(cards):
        if isinstance(cards, list):
            for card in cards:
                if isinstance(card, dict) and str(card.get("id") or "") in seeds:
                    card["seed"] = seeds[str(card["id"])]

    update_cards(extender.get("clips"))
    for container in (extender, extender.get("settings", {})):
        raw = container.get("clips_json")
        if not isinstance(raw, str):
            continue
        try:
            state = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(state, dict):
            continue
        update_cards(state.get("clips"))
        timelines = state.get("mode_clips")
        if isinstance(timelines, dict):
            update_cards(timelines.get(mode))
        container["clips_json"] = json.dumps(state, ensure_ascii=False)


def _build_project_archive(owner_id, requested_name, project_payload, output_path):
    project_payload = copy.deepcopy(project_payload)
    generation_mode = _generation_mode_from_project_payload(project_payload)
    motion_context = _motion_context_from_project_payload(project_payload)
    random_access = generation_mode == "fl2va" or (generation_mode == "ref2va" and not motion_context)
    extender_meta = project_payload.setdefault("extender", {})
    extender_meta["generation_mode"] = generation_mode
    extender_meta["motion_context"] = bool(motion_context)
    settings_meta = extender_meta.setdefault("settings", {})
    if isinstance(settings_meta, dict):
        settings_meta["generation_mode"] = generation_mode
        settings_meta["motion_context"] = bool(motion_context)
    refs = _refs_from_project_payload(project_payload)
    refs = _write_refs_to_project_payload(project_payload, refs)

    # A portable project is only useful when every referenced image is actually
    # embedded. Fail loudly instead of silently writing a project that depends on
    # a local cache entry which may not exist on the destination machine.
    ref_files = []
    source_ref_files = []
    for index, ref in enumerate(refs, start=1):
        if ref is None:
            continue
        path = _ref_path(ref.get("id"))
        if not path.exists():
            raise FileNotFoundError(
                f"MiniMax H3 Extender Project: reference {index} is missing from the internal store. "
                "Reload that reference image before saving the project."
            )
        width, height = _validate_reference_file(path)
        ref["width"] = int(width)
        ref["height"] = int(height)
        ref["size_bytes"] = int(path.stat().st_size)
        ref_files.append((index, ref, path))

        # If the visible ref is an edited derivative, also embed the immutable
        # source pixels. This keeps Reset meaningful after Save/Load and on
        # another machine.
        source_id = str(ref.get("source_id") or ref.get("id") or "").lower().strip()
        if source_id != str(ref.get("id") or "").lower().strip():
            source_path = _ref_path(source_id)
            if not source_path.exists():
                raise FileNotFoundError(
                    f"MiniMax H3 Extender Project: original source for reference {index} is missing. "
                    "Reload that reference image before saving the project."
                )
            _validate_reference_file(source_path)
            source_ref_files.append((index, source_id, source_path))
    _write_refs_to_project_payload(project_payload, refs)

    frame_files = []
    frame_source_files = []
    for clip_index, kind, ref in _fl2va_frame_entries(project_payload):
        path = _ref_path(ref.get("id"))
        if not path.exists():
            raise FileNotFoundError(
                f"MiniMax H3 Extender Project: FL2VA clip {clip_index} {kind} frame is missing from the internal store."
            )
        width, height = _validate_reference_file(path)
        ref["width"] = int(width)
        ref["height"] = int(height)
        ref["size_bytes"] = int(path.stat().st_size)
        frame_files.append((clip_index, kind, ref, path))

        # FL2VA keyframes use the same non-destructive image editor as internal
        # references. Preserve their immutable source pixels too, so Reset still
        # means the original image after a portable .ext Save/Load.
        source_id = str(ref.get("source_id") or ref.get("id") or "").lower().strip()
        if source_id != str(ref.get("id") or "").lower().strip():
            source_path = _ref_path(source_id)
            if not source_path.exists():
                raise FileNotFoundError(
                    f"MiniMax H3 Extender Project: original source for FL2VA clip {clip_index} {kind} frame is missing."
                )
            _validate_reference_file(source_path)
            frame_source_files.append((clip_index, kind, source_id, source_path))

    # Ref2VA local-per-clip references are portable too. Image refs reuse the
    # same content-addressed PNG store; local video/audio keep their original
    # uploaded bytes in a separate content-addressed media store.
    local_image_files = []
    local_media_files = []
    project_clips = _clips_from_project_payload(project_payload)
    local_image_refs, local_media_refs = _local_ref_assets_from_clips(project_clips)
    continue_source_ref = _continue_video_from_project_payload(project_payload)
    if continue_source_ref is not None:
        local_media_refs = dict(local_media_refs)
        local_media_refs[str(continue_source_ref["id"])] = continue_source_ref
    for ref_id in sorted(local_image_refs):
        path = _ref_path(ref_id)
        if not path.exists():
            raise FileNotFoundError(
                f"MiniMax H3 Extender Project: local image reference {ref_id[:10]} is missing from the internal store."
            )
        _validate_reference_file(path)
        local_image_files.append((ref_id, path))
    for media_id, media in sorted(local_media_refs.items()):
        path = _local_media_path(media_id)
        if not path.exists():
            raise FileNotFoundError(
                f"MiniMax H3 Extender Project: local {media['kind']} reference '{media['original_name']}' is missing."
            )
        media_limit = (
            MAX_CONTINUE_VIDEO_UPLOAD_BYTES
            if continue_source_ref is not None and str(media_id) == str(continue_source_ref.get("id") or "")
            else MAX_LOCAL_MEDIA_UPLOAD_BYTES
        )
        if int(path.stat().st_size) > int(media_limit):
            raise ValueError(
                f"MiniMax H3 Extender Project: local media '{media['original_name']}' exceeds the portable-project size limit."
            )
        local_media_files.append((media_id, media, path))

    final_settings = (project_payload.get("final_decode") or {})
    final_settings = final_settings.get("settings", {}) if isinstance(final_settings, dict) else {}
    relay_requested_for_project = bool(
        isinstance(final_settings, dict)
        and final_settings.get("relayvsr_x2", False)
        and final_settings.get("relayvsr_cache_allowed", True)
    )
    try:
        expected_relay_detail = float(final_settings.get("relayvsr_detail", 50)) / 100.0
    except (ValueError, TypeError):
        expected_relay_detail = 0.5
    # Capture validity BEFORE compaction, which can rewrite the same H3 latent
    # content at new offsets without changing any resulting video frames.
    from .relayvsr_final import (
        relay_cache_is_current, _h3_cache_identity, _h3_semantic_signature,
    )
    cache_owner = _project_cache_owner_id(owner_id, generation_mode, motion_context)
    pre_compact_data, _ = _chain_paths(cache_owner)
    face_requested = bool(isinstance(final_settings, dict) and final_settings.get("face_refine_enabled", False))
    face_before = None
    if face_requested:
        from .face_refine_final import current_face_cache, relay_matches_face, face_cache_paths
        face_before = current_face_cache(pre_compact_data)
        relay_requested_for_project = bool(relay_requested_for_project and relay_matches_face(pre_compact_data, face_before))
    pre_face_semantics = (_h3_semantic_signature(_load_manifest_from_paths(*_chain_paths(cache_owner)))
                          if face_before is not None else None)
    relay_was_current = bool(
        relay_requested_for_project and relay_cache_is_current(
            pre_compact_data, expected_detail=expected_relay_detail, expected_face_source=face_requested
        )
    )
    pre_compact_manifest = _load_manifest_from_paths(*_chain_paths(cache_owner)) if relay_was_current else None
    pre_compact_semantics = (
        _h3_semantic_signature(pre_compact_manifest)
        if isinstance(pre_compact_manifest, dict) else None
    )

    # FL2VA random-access editing is append-only for speed. Save Project is the
    # natural point to force compaction so both the live cache and portable .ext
    # contain only currently referenced latent/PCM blobs.
    if generation_mode == "fl2va":
        try:
            compact_fl2va_cache(owner_id, force=True)
        except Exception as exc:
            # Save Project must remain reliable even if Windows temporarily has
            # an mmap handle open on the cache. In that rare case the archive is
            # still correct; it may simply include unreclaimed stale bytes.
            print(f"[WARNING] MiniMax H3 Extender: FL2VA Save Project compaction skipped: {exc}")
    elif generation_mode == "ref2va" and not motion_context:
        try:
            from .ref2va_independent import compact_cache as compact_ref2va_independent_cache
            compact_ref2va_independent_cache(owner_id, force=True)
        except Exception as exc:
            print(f"[WARNING] MiniMax H3 Extender: independent Ref2VA Save Project compaction skipped: {exc}")

    snapshot = _project_cache_snapshot(owner_id, project_payload)
    face_snapshot = None
    if face_before is not None and snapshot is not None and pre_face_semantics == _h3_semantic_signature(snapshot["manifest"]):
        # Rebind after compaction only when the visible timeline stayed identical.
        face_meta = dict(face_before[1])
        face_meta["h3_state"] = _h3_cache_identity(snapshot["data_path"], snapshot["manifest"])
        _write_json_atomic(face_cache_paths(snapshot["data_path"])[1], face_meta)
        face_snapshot = (face_before[0], face_meta)
    # The physical cache may have been compacted by Save Project. Its byte
    # offsets/mtime changed, but its clips are the same. Rebind ONLY a Relay
    # cache proven valid immediately before that compaction.
    if (relay_was_current and snapshot is not None and pre_compact_semantics
            and pre_compact_semantics == _h3_semantic_signature(snapshot["manifest"])):
        relay_video_path, relay_meta_path = _project_relay_cache_paths(snapshot["data_path"])
        try:
            relay_metadata_before = json.loads(relay_meta_path.read_text(encoding="utf-8"))
            rebinding = _h3_cache_identity(snapshot["data_path"], snapshot["manifest"])
            if relay_metadata_before.get("h3_state") != rebinding:
                relay_metadata_before["h3_state"] = rebinding
                _write_json_atomic(relay_meta_path, relay_metadata_before)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[WARNING] MiniMax H3 Extender: unable to rebind RelayVSR after compaction: {exc}")
    if snapshot is not None:
        _restore_project_generation_seeds(project_payload, snapshot["manifest"])
    continuity_files = (
        fl2va_project_continuity_files(
            snapshot["data_path"], snapshot["manifest"].get("segments", [])
        )
        if generation_mode == "fl2va" and snapshot is not None
        else []
    )

    final_video_files = []
    if snapshot is not None:
        if random_access:
            final_dir = Path(snapshot["data_path"]).with_suffix(".fl2va.video")
            if final_dir.exists():
                # Save/Load must preserve the exact runtime state of a COMPUTED
                # Full-Batch checkpoint.  The neutral per-plan .mp4 cache is the
                # decoded checkpoint used by _ensure_plan_video_cache(); saving
                # only .final.* sidecars forced a VideoVAE rebuild after Load
                # even though the plan still appeared COMPUTED in the UI.
                #
                # Keep all video containers for live plans (.mp4/.mkv), including
                # neutral plan caches, trimmed .prev.mp4 helpers and exact-final
                # sidecars. Continuity PNG/JSON are already archived separately.
                final_video_files = sorted(
                    [
                        p for p in final_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in {".mp4", ".mkv"}
                    ]
                )
        else:
            final_dir = Path(snapshot["data_path"]).with_suffix(".final.video")
            if final_dir.exists():
                final_video_files = sorted([p for p in final_dir.iterdir() if p.is_file()])

    relay_video = None
    relay_sidecar = None
    relay_metadata = None
    if snapshot is not None and relay_requested_for_project:
        candidate_video, candidate_sidecar = _project_relay_cache_paths(snapshot["data_path"])
        if relay_cache_is_current(
            snapshot["data_path"], snapshot["manifest"], expected_detail=expected_relay_detail, expected_face_source=face_requested
        ):
            relay_video, relay_sidecar = candidate_video, candidate_sidecar
            relay_metadata = json.loads(relay_sidecar.read_text(encoding="utf-8"))
        else:
            print("[INFO] MiniMax H3 Extender: skipping stale/missing RelayVSR cache in portable project.")

    if snapshot is not None:
        cache_resolution = _base_resolution_from_manifest(snapshot.get("manifest"))
        if cache_resolution is not None:
            extender_payload = project_payload.setdefault("extender", {})
            resolution = extender_payload.setdefault("resolution", {})
            if isinstance(resolution, dict):
                resolution["resolved_width"] = int(cache_resolution["width"])
                resolution["resolved_height"] = int(cache_resolution["height"])
                resolution["source"] = "disk_cache"

    archive_meta = {
        "format": PROJECT_FORMAT,
        "format_version": PROJECT_FORMAT_VERSION,
        "created_at": _project_now_iso(),
        "extender_build": BUILD,
        "cache_version": CACHE_VERSION,
        "source_owner_id": str(owner_id),
        "project_name": Path(_project_filename(requested_name)).stem,
        "generation_mode": generation_mode,
        "project": project_payload,
        "references": {
            "count": int(len(ref_files)),
            "embedded": True,
            "original_sources": int(len(source_ref_files)),
            "fl2va_frames": int(len(frame_files)),
            "fl2va_original_sources": int(len(frame_source_files)),
            "local_images": int(len(local_image_files)),
            "local_media": int(len(local_media_files)),
            "continue_existing_video": bool(continue_source_ref is not None),
        },
        "cache": {
            "present": snapshot is not None,
            "clip_count": int(len(snapshot["manifest"].get("segments", []))) if snapshot else 0,
            "frame_count": int(snapshot["manifest"].get("final_frame_count", 0)) if snapshot else 0,
            "has_committed_preview": bool(snapshot and snapshot["preview_path"].exists()),
            "has_portable_full_preview": bool(snapshot and snapshot.get("preview_is_full", False)),
            "has_decoded_audio_cache": bool(snapshot and int(snapshot.get("audio_limit", 0)) > 0),
            "face_refine_final": bool(face_snapshot),
            "relayvsr_x2": {
                "present": bool(relay_video is not None and relay_sidecar is not None),
                "video": "cache/relayvsr_x2.mp4" if relay_video is not None and relay_sidecar is not None else "",
                "meta": "cache/relayvsr_x2.json" if relay_video is not None and relay_sidecar is not None else "",
                "detail": (
                    None if relay_metadata is None else float(relay_metadata.get("detail", 0.5))
                ),
            },
            "final_video_files": [
                f"cache/final_video/{path.name}" for path in final_video_files
            ],
            "fl2va_continuity": [
                {
                    "clip_id": str(item["clip_id"]),
                    "signature": str(item.get("signature") or ""),
                    "png": f"cache/fl2va_continuity/{index:04d}.png",
                    "meta": f"cache/fl2va_continuity/{index:04d}.json",
                }
                for index, item in enumerate(continuity_files, start=1)
            ],
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        project_bytes = json.dumps(
            archive_meta,
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        zf.writestr("project.json", project_bytes, compress_type=zipfile.ZIP_DEFLATED)

        for index, ref, path in ref_files:
            zf.write(
                path,
                arcname=f"refs/ref_{index}.png",
                compress_type=zipfile.ZIP_STORED,
            )
        for index, source_id, source_path in source_ref_files:
            zf.write(
                source_path,
                arcname=f"refs/original_ref_{index}.png",
                compress_type=zipfile.ZIP_STORED,
            )
        for clip_index, kind, ref, path in frame_files:
            zf.write(
                path,
                arcname=f"fl2va/clip_{clip_index}_{kind}.png",
                compress_type=zipfile.ZIP_STORED,
            )
        for clip_index, kind, source_id, source_path in frame_source_files:
            zf.write(
                source_path,
                arcname=f"fl2va/original_clip_{clip_index}_{kind}.png",
                compress_type=zipfile.ZIP_STORED,
            )
        for ref_id, path in local_image_files:
            zf.write(
                path,
                arcname=f"local_refs/images/{ref_id}.png",
                compress_type=zipfile.ZIP_STORED,
            )
        for media_id, media, path in local_media_files:
            zf.write(
                path,
                arcname=f"local_refs/media/{media_id}.bin",
                compress_type=zipfile.ZIP_STORED,
            )

        for index, item in enumerate(continuity_files, start=1):
            zf.write(
                item["png_path"],
                arcname=f"cache/fl2va_continuity/{index:04d}.png",
                compress_type=zipfile.ZIP_STORED,
            )
            zf.write(
                item["meta_path"],
                arcname=f"cache/fl2va_continuity/{index:04d}.json",
                compress_type=zipfile.ZIP_DEFLATED,
            )

        for path in final_video_files:
            zf.write(
                path,
                arcname=f"cache/final_video/{path.name}",
                compress_type=zipfile.ZIP_STORED,
            )

        if face_snapshot is not None:
            zf.write(face_snapshot[0], arcname="cache/face_final.mp4", compress_type=zipfile.ZIP_STORED)
            portable_face_meta = dict(face_snapshot[1])
            portable_face_meta.pop("preview_file", None)  # Local fallback filename, not portable.
            zf.writestr("cache/face_final.json", json.dumps(portable_face_meta), compress_type=zipfile.ZIP_DEFLATED)

        if relay_video is not None and relay_sidecar is not None:
            zf.write(
                relay_video,
                arcname="cache/relayvsr_x2.mp4",
                compress_type=zipfile.ZIP_STORED,
            )
            zf.write(
                relay_sidecar,
                arcname="cache/relayvsr_x2.json",
                compress_type=zipfile.ZIP_DEFLATED,
            )

        if snapshot is not None:
            manifest_bytes = json.dumps(
                snapshot["manifest"],
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")
            zf.writestr("cache/chain.json", manifest_bytes, compress_type=zipfile.ZIP_DEFLATED)
            _zip_write_prefix(
                zf,
                "cache/chain.h3cache",
                snapshot["data_path"],
                snapshot["data_limit"],
            )
            if int(snapshot.get("audio_limit", 0)) > 0:
                _zip_write_prefix(
                    zf,
                    "cache/chain.audio.h3cache",
                    snapshot["audio_path"],
                    snapshot["audio_limit"],
                )
            if snapshot["preview_path"].exists():
                zf.write(
                    snapshot["preview_path"],
                    arcname="cache/chain.preview.mp4",
                    compress_type=zipfile.ZIP_STORED,
                )
    return archive_meta

def _safe_zip_member(name):
    value = str(name or "").replace("\\", "/")
    if not value or value.startswith("/"):
        return False
    parts = [p for p in value.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return False
    return True


def _zip_copy_member(zf, member_name, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member_name, "r") as src, open(destination, "wb") as dst:
        while True:
            chunk = src.read(PROJECT_COPY_CHUNK)
            if not chunk:
                break
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())


def _project_relay_cache_paths(data_path):
    root = Path(data_path)
    return root.with_suffix(".relayvsr_x2.mp4"), root.with_suffix(".relayvsr_x2.json")


def _replace_cache_transaction(
    owner_id,
    new_data=None,
    new_manifest=None,
    new_preview=None,
    new_audio=None,
    new_final_video_dir=None,
    new_relay_video=None,
    new_relay_sidecar=None,
    generation_mode="ref2va",
    motion_context=True,
    new_face_video=None,
    new_face_sidecar=None,
):
    mode = _normalize_generation_mode(generation_mode)
    random_access = mode == "fl2va" or (mode == "ref2va" and not bool(motion_context))
    cache_owner = _project_cache_owner_id(owner_id, mode, motion_context)
    target_data, target_manifest = _chain_paths(cache_owner)
    target_preview = _decoded_preview_cache_path(target_data)
    target_preview_video = _decoded_preview_video_cache_path(target_data)
    target_audio = _decoded_audio_cache_path(target_data)
    target_relay_video, target_relay_sidecar = _project_relay_cache_paths(target_data)
    target_fl2va_video_dir = target_data.with_suffix(".fl2va.video")
    target_ref2va_final_video_dir = target_data.with_suffix(".final.video")
    target_final_video_dir = (
        target_fl2va_video_dir if random_access else target_ref2va_final_video_dir
    )
    # The video-only preview prefix is derived and is intentionally not stored
    # in .ext. The decoded-audio cache is primary cache data and is restored
    # together with the latent chain when present. RelayVSR belongs to this
    # project-specific cache too, so loading another project replaces it.
    targets = [
        target_data, target_manifest, target_preview, target_preview_video, target_audio,
        target_relay_video, target_relay_sidecar,
        target_data.with_suffix(".face_final.mp4"), target_data.with_suffix(".face_final.json"),
    ]
    backups = []
    token = uuid.uuid4().hex[:10]

    try:
        # Exact-final sidecars are primary no-reencode cache data in v2.5.8.
        # Move the whole directory aside transactionally so a failed project
        # import can restore it just like the latent/audio files.
        if target_final_video_dir.exists():
            backup = target_final_video_dir.with_name(
                target_final_video_dir.name + f".project_backup_{token}"
            )
            os.replace(target_final_video_dir, backup)
            backups.append((target_final_video_dir, backup))
        for target in targets:
            if target.exists():
                backup = target.with_name(target.name + f".project_backup_{token}")
                os.replace(target, backup)
                backups.append((target, backup))

        if new_data is not None and new_manifest is not None:
            os.replace(str(new_data), target_data)
            os.replace(str(new_manifest), target_manifest)
            if new_preview is not None and Path(new_preview).exists():
                os.replace(str(new_preview), target_preview)
            if new_audio is not None and Path(new_audio).exists():
                os.replace(str(new_audio), target_audio)
            if new_final_video_dir is not None and Path(new_final_video_dir).exists():
                target_final_video_dir.mkdir(parents=True, exist_ok=True)
                for source in Path(new_final_video_dir).iterdir():
                    if source.is_file():
                        os.replace(str(source), target_final_video_dir / source.name)
            if new_relay_video is not None and Path(new_relay_video).exists():
                os.replace(str(new_relay_video), target_relay_video)
            if new_relay_sidecar is not None and Path(new_relay_sidecar).exists():
                os.replace(str(new_relay_sidecar), target_relay_sidecar)
            if new_face_video is not None and new_face_sidecar is not None:
                os.replace(str(new_face_video), target_data.with_suffix(".face_final.mp4"))
                os.replace(str(new_face_sidecar), target_data.with_suffix(".face_final.json"))
        # No imported cache means an intentionally empty project. The old cache
        # remains only in backups until this transaction succeeds.
    except Exception:
        for target in targets:
            try:
                target.unlink(missing_ok=True)
            except Exception:
                pass
        if target_final_video_dir.exists():
            shutil.rmtree(target_final_video_dir, ignore_errors=True)
        for target, backup in reversed(backups):
            if backup.exists():
                os.replace(backup, target)
        raise
    else:
        for _, backup in backups:
            try:
                if backup.is_dir():
                    shutil.rmtree(backup, ignore_errors=True)
                else:
                    backup.unlink(missing_ok=True)
            except Exception:
                pass


def _import_project_archive(owner_id, archive_path):
    archive_path = Path(archive_path)
    work_root = _project_temp_root() / f"import_{uuid.uuid4().hex}"
    work_root.mkdir(parents=True, exist_ok=True)
    new_data = work_root / "chain.h3cache"
    new_manifest = work_root / "chain.json"
    new_audio = work_root / "chain.audio.h3cache"
    new_preview = work_root / "chain.preview.mp4"
    new_final_video_dir = work_root / "final_video"
    new_relay_video = work_root / "relayvsr_x2.mp4"
    new_relay_sidecar = work_root / "relayvsr_x2.json"
    new_face_video = new_data.with_suffix(".face_final.mp4")
    new_face_sidecar = new_data.with_suffix(".face_final.json")
    continuity_restore = []

    try:
        with zipfile.ZipFile(archive_path, "r", allowZip64=True) as zf:
            for info in zf.infolist():
                if not _safe_zip_member(info.filename):
                    raise ValueError(
                        f"MiniMax H3 Extender Project: unsafe ZIP entry '{info.filename}'."
                    )

            names = set(zf.namelist())
            if "project.json" not in names:
                raise ValueError("MiniMax H3 Extender Project: project.json is missing.")
            pinfo = zf.getinfo("project.json")
            if int(pinfo.file_size) > PROJECT_JSON_MAX_BYTES:
                raise ValueError("MiniMax H3 Extender Project: project.json is unexpectedly large.")

            with zf.open("project.json", "r") as f:
                archive_meta = json.loads(f.read().decode("utf-8"))
            if archive_meta.get("format") != PROJECT_FORMAT:
                raise ValueError("MiniMax H3 Extender Project: unsupported project file.")
            format_version = int(archive_meta.get("format_version", -1))
            if format_version not in PROJECT_SUPPORTED_VERSIONS:
                supported = ", ".join(str(v) for v in sorted(PROJECT_SUPPORTED_VERSIONS))
                raise ValueError(
                    "MiniMax H3 Extender Project: incompatible project format "
                    f"{format_version} (supported: {supported})."
                )

            project_payload = archive_meta.get("project", {})
            if not isinstance(project_payload, dict):
                raise ValueError("MiniMax H3 Extender Project: invalid project metadata.")
            loaded_final = project_payload.get("final_decode")
            loaded_final_settings = loaded_final.get("settings") if isinstance(loaded_final, dict) else None
            loaded_relay_requested = bool(
                isinstance(loaded_final_settings, dict)
                and loaded_final_settings.get("relayvsr_x2", False)
            )
            loaded_face_requested = bool(isinstance(loaded_final_settings, dict) and loaded_final_settings.get("face_refine_enabled", False))
            try:
                loaded_relay_detail = float((loaded_final_settings or {}).get("relayvsr_detail", 50)) / 100.0
            except (ValueError, TypeError):
                loaded_relay_detail = 0.5
            generation_mode = _generation_mode_from_project_payload(project_payload)
            motion_context = _motion_context_from_project_payload(project_payload)
            random_access = generation_mode == "fl2va" or (generation_mode == "ref2va" and not motion_context)
            # Archives created before FL2VA/Motion toggle have no markers and are
            # therefore classic causal Ref2VA with Motion Context enabled.
            project_payload.setdefault("extender", {})["generation_mode"] = generation_mode
            project_payload["extender"]["motion_context"] = bool(motion_context)
            project_payload["extender"].setdefault("settings", {})["generation_mode"] = generation_mode
            project_payload["extender"]["settings"]["motion_context"] = bool(motion_context)
            clips = _clips_from_project_payload(project_payload)
            project_prompt_pack_signature = _prompt_pack_signature_from_project_payload(project_payload)

            # Restore local per-clip assets. Their ids are content hashes, so the
            # clip JSON stays stable across machines and no slot remapping occurs.
            local_image_refs, local_media_refs = _local_ref_assets_from_clips(clips)
            continue_source_ref = _continue_video_from_project_payload(project_payload)
            if continue_source_ref is not None:
                local_media_refs = dict(local_media_refs)
                local_media_refs[str(continue_source_ref["id"])] = continue_source_ref
            for ref_id in sorted(local_image_refs):
                member = f"local_refs/images/{ref_id}.png"
                if member not in names:
                    raise ValueError(
                        f"MiniMax H3 Extender Project: local image reference {ref_id[:10]} is missing."
                    )
                info = zf.getinfo(member)
                if int(info.file_size) > MAX_REF_UPLOAD_BYTES:
                    raise ValueError("MiniMax H3 Extender Project: local image reference is unexpectedly large.")
                temp_ref = work_root / f"local_image_{ref_id}.png"
                _zip_copy_member(zf, member, temp_ref)
                restored = _store_project_reference(
                    temp_ref, local_image_refs[ref_id].get("original_name") or "local_ref.png"
                )
                if str(restored.get("id") or "") != str(ref_id):
                    raise ValueError("MiniMax H3 Extender Project: local image reference failed its integrity check.")

            for media_id, media in sorted(local_media_refs.items()):
                member = f"local_refs/media/{media_id}.bin"
                if member not in names:
                    raise ValueError(
                        f"MiniMax H3 Extender Project: local {media['kind']} reference '{media['original_name']}' is missing."
                    )
                info = zf.getinfo(member)
                media_limit = (
                    MAX_CONTINUE_VIDEO_UPLOAD_BYTES
                    if continue_source_ref is not None and str(media_id) == str(continue_source_ref.get("id") or "")
                    else MAX_LOCAL_MEDIA_UPLOAD_BYTES
                )
                if int(info.file_size) > int(media_limit):
                    raise ValueError("MiniMax H3 Extender Project: local media reference is unexpectedly large.")
                temp_media = work_root / f"local_media_{media_id}.bin"
                _zip_copy_member(zf, member, temp_media)
                if _hash_file(temp_media) != str(media_id):
                    raise ValueError("MiniMax H3 Extender Project: local media reference failed its integrity check.")
                _probe_media_file(temp_media, media["kind"])
                target_media = _local_media_path(media_id)
                if not target_media.exists():
                    shutil.copyfile(temp_media, target_media)

            # v2 embeds the real reference pixels. Import each image into the
            # Extender's content-addressed store and rewrite the returned project
            # metadata to the local ids. v1 projects remain fully loadable; they
            # simply have no embedded internal references.
            saved_refs = _refs_from_project_payload(project_payload)
            imported_refs = _empty_refs()
            if format_version >= 2:
                for index in range(1, MAX_IMAGE_REFS + 1):
                    member = f"refs/ref_{index}.png"
                    saved = saved_refs[index - 1]
                    if member not in names:
                        if saved is not None:
                            raise ValueError(
                                f"MiniMax H3 Extender Project: embedded reference {index} is missing."
                            )
                        continue
                    ref_info = zf.getinfo(member)
                    if int(ref_info.file_size) > MAX_REF_UPLOAD_BYTES:
                        raise ValueError(
                            f"MiniMax H3 Extender Project: reference {index} exceeds the allowed image size."
                        )
                    extracted = work_root / f"ref_{index}.png"
                    _zip_copy_member(zf, member, extracted)
                    desc = _store_project_reference(
                        extracted,
                        (saved or {}).get("original_name") if isinstance(saved, dict) else f"ref_{index}.png",
                    )
                    if isinstance(saved, dict) and saved.get("id") and desc["id"] != saved.get("id"):
                        raise ValueError(
                            f"MiniMax H3 Extender Project: reference {index} failed its integrity check."
                        )

                    saved_source_id = (
                        str(saved.get("source_id") or saved.get("id") or desc["id"]).lower().strip()
                        if isinstance(saved, dict)
                        else desc["id"]
                    )
                    source_member = f"refs/original_ref_{index}.png"
                    if source_member in names:
                        source_info = zf.getinfo(source_member)
                        if int(source_info.file_size) > MAX_REF_UPLOAD_BYTES:
                            raise ValueError(
                                f"MiniMax H3 Extender Project: original reference {index} exceeds the allowed image size."
                            )
                        source_extracted = work_root / f"original_ref_{index}.png"
                        _zip_copy_member(zf, source_member, source_extracted)
                        source_desc = _store_project_reference(
                            source_extracted,
                            (saved or {}).get("original_name") if isinstance(saved, dict) else f"ref_{index}.png",
                        )
                        if _ref_id_is_safe(saved_source_id) and source_desc["id"] != saved_source_id:
                            raise ValueError(
                                f"MiniMax H3 Extender Project: original reference {index} failed its integrity check."
                            )
                        desc["source_id"] = source_desc["id"]
                    else:
                        # v2 projects created before v14.49 only embedded the
                        # currently used pixels. They remain loadable; that image
                        # becomes their reset baseline because the older archive
                        # contains no recoverable original.
                        desc["source_id"] = desc["id"]

                    if isinstance(saved, dict) and desc["source_id"] != desc["id"]:
                        for key in ("saturation", "contrast", "brightness"):
                            try:
                                desc[key] = max(0.0, min(200.0, float(saved.get(key, 100) or 100)))
                            except Exception:
                                desc[key] = 100.0
                    if isinstance(saved, dict):
                        external_signature = str(saved.get("external_signature") or "").lower().strip()
                        if _ref_id_is_safe(external_signature):
                            desc["external_signature"] = external_signature
                    imported_refs[index - 1] = desc
                imported_refs = _normalize_ref_descriptors(imported_refs)
            _write_refs_to_project_payload(project_payload, imported_refs)

            if generation_mode == "fl2va":
                for clip_index, cfg in enumerate(clips, start=1):
                    targets = [
                        ("first", cfg.get("first_frame"), ("frame", "first_frame")),
                        ("last", cfg.get("last_frame"), ("frame", "last_frame")),
                    ]
                    for guide_index, guide in enumerate(cfg.get("guides") or []):
                        if isinstance(guide, dict):
                            targets.append(
                                (f"guide_{guide_index + 1}", guide.get("frame"), ("guide", guide_index))
                            )

                    for kind, saved, assign_target in targets:
                        if saved is None:
                            continue
                        archive_kind = kind
                        member = f"fl2va/clip_{clip_index}_{archive_kind}.png"
                        # v2.2.x portable projects stored their only AddGuide
                        # image under the legacy unsuffixed guide filename.
                        if (
                            kind == "guide_1"
                            and member not in names
                            and f"fl2va/clip_{clip_index}_guide.png" in names
                        ):
                            archive_kind = "guide"
                            member = f"fl2va/clip_{clip_index}_guide.png"
                        if member not in names:
                            raise ValueError(
                                f"MiniMax H3 Extender Project: embedded FL2VA clip {clip_index} {kind} frame is missing."
                            )
                        info = zf.getinfo(member)
                        if int(info.file_size) > MAX_REF_UPLOAD_BYTES:
                            raise ValueError(
                                f"MiniMax H3 Extender Project: FL2VA clip {clip_index} {kind} frame exceeds the allowed image size."
                            )
                        extracted = work_root / f"fl2va_{clip_index}_{kind}.png"
                        _zip_copy_member(zf, member, extracted)
                        desc = _store_project_reference(
                            extracted,
                            (saved or {}).get("original_name") if isinstance(saved, dict) else f"clip_{clip_index}_{kind}.png",
                        )
                        if isinstance(saved, dict) and saved.get("id") and desc["id"] != saved.get("id"):
                            raise ValueError(
                                f"MiniMax H3 Extender Project: FL2VA clip {clip_index} {kind} frame failed its integrity check."
                            )

                        saved_source_id = (
                            str(saved.get("source_id") or saved.get("id") or desc["id"]).lower().strip()
                            if isinstance(saved, dict)
                            else desc["id"]
                        )
                        source_member = f"fl2va/original_clip_{clip_index}_{archive_kind}.png"
                        if source_member in names:
                            source_info = zf.getinfo(source_member)
                            if int(source_info.file_size) > MAX_REF_UPLOAD_BYTES:
                                raise ValueError(
                                    f"MiniMax H3 Extender Project: original FL2VA clip {clip_index} {kind} frame exceeds the allowed image size."
                                )
                            source_extracted = work_root / f"original_fl2va_{clip_index}_{kind}.png"
                            _zip_copy_member(zf, source_member, source_extracted)
                            source_desc = _store_project_reference(
                                source_extracted,
                                (saved or {}).get("original_name") if isinstance(saved, dict) else f"clip_{clip_index}_{kind}.png",
                            )
                            if _ref_id_is_safe(saved_source_id) and source_desc["id"] != saved_source_id:
                                raise ValueError(
                                    f"MiniMax H3 Extender Project: original FL2VA clip {clip_index} {kind} frame failed its integrity check."
                                )
                            desc["source_id"] = source_desc["id"]
                        else:
                            desc["source_id"] = desc["id"]

                        if isinstance(saved, dict) and desc["source_id"] != desc["id"]:
                            for adjustment_key in ("saturation", "contrast", "brightness"):
                                try:
                                    desc[adjustment_key] = max(
                                        0.0,
                                        min(200.0, float(saved.get(adjustment_key, 100) or 100)),
                                    )
                                except Exception:
                                    desc[adjustment_key] = 100.0

                        target_type, target_value = assign_target
                        if target_type == "frame":
                            cfg[target_value] = desc
                        else:
                            cfg["guides"][int(target_value)]["frame"] = desc
                _write_clips_to_project_payload(project_payload, clips, generation_mode)

            has_data = "cache/chain.h3cache" in names
            has_manifest = "cache/chain.json" in names
            if has_data != has_manifest:
                raise ValueError("MiniMax H3 Extender Project: incomplete cache payload.")

            imported_manifest = None
            if has_data:
                _zip_copy_member(zf, "cache/chain.h3cache", new_data)
                _zip_copy_member(zf, "cache/chain.json", new_manifest)
                if "cache/chain.audio.h3cache" in names:
                    _zip_copy_member(zf, "cache/chain.audio.h3cache", new_audio)
                if "cache/chain.preview.mp4" in names:
                    _zip_copy_member(zf, "cache/chain.preview.mp4", new_preview)

                final_members = sorted(
                    name for name in names
                    if name.startswith("cache/final_video/") and not name.endswith("/")
                )
                if final_members:
                    new_final_video_dir.mkdir(parents=True, exist_ok=True)
                    for member in final_members:
                        base = Path(member).name
                        if not base or base != member.split("/")[-1]:
                            raise ValueError(
                                "MiniMax H3 Extender Project: invalid final video cache entry."
                            )
                        _zip_copy_member(zf, member, new_final_video_dir / base)

                relay_video_member = "cache/relayvsr_x2.mp4"
                relay_meta_member = "cache/relayvsr_x2.json"
                relay_meta = None
                if loaded_relay_requested and relay_video_member in names and relay_meta_member in names:
                    relay_info = zf.getinfo(relay_video_member)
                    meta_info = zf.getinfo(relay_meta_member)
                    if 0 < int(relay_info.file_size) and 0 < int(meta_info.file_size) <= 256 * 1024:
                        _zip_copy_member(zf, relay_meta_member, new_relay_sidecar)
                        try:
                            relay_meta = json.loads(new_relay_sidecar.read_text(encoding="utf-8"))
                            if (not isinstance(relay_meta, dict)
                                    or int(relay_meta.get("format", 0) or 0) != 1
                                    or bool(relay_meta.get("face_source", False)) != loaded_face_requested
                                    or not re.fullmatch(r"[0-9a-f]{64}", str(relay_meta.get("source_sha256", "")))
                                    or not isinstance(relay_meta.get("h3_state"), dict)
                                    or abs(float(relay_meta.get("detail", -1)) - loaded_relay_detail) > 1e-8):
                                relay_meta = None
                        except (OSError, ValueError, TypeError):
                            relay_meta = None
                        if relay_meta is not None:
                            _zip_copy_member(zf, relay_video_member, new_relay_video)
                # Older .ext files can have unbound Relay sidecars. The H3
                # project remains loadable; only the unverifiable upscale is
                # discarded rather than silently attached to the wrong video.
                if relay_meta is None:
                    new_relay_video.unlink(missing_ok=True)
                    new_relay_sidecar.unlink(missing_ok=True)

                imported_manifest = _load_manifest_from_paths(new_data, new_manifest)
                if imported_manifest is None:
                    raise ValueError("MiniMax H3 Extender Project: cache manifest is empty.")

                imported_face = None
                if loaded_face_requested and "cache/face_final.mp4" in names and "cache/face_final.json" in names:
                    if 0 < zf.getinfo("cache/face_final.json").file_size <= 256 * 1024:
                        from .face_refine_final import current_face_cache
                        _zip_copy_member(zf, "cache/face_final.mp4", new_face_video)
                        _zip_copy_member(zf, "cache/face_final.json", new_face_sidecar)
                        imported_face = current_face_cache(new_data, imported_manifest, portable=True)
                if imported_face is None:
                    new_face_video.unlink(missing_ok=True)
                    new_face_sidecar.unlink(missing_ok=True)
                if loaded_face_requested and (imported_face is None or not relay_meta or relay_meta.get("source_sha256") != imported_face[1]["source_sha256"]):
                    new_relay_video.unlink(missing_ok=True)
                    new_relay_sidecar.unlink(missing_ok=True)

                if new_relay_video.exists() and new_relay_sidecar.exists():
                    from .relayvsr_final import _h3_cache_identity
                    state = _h3_cache_identity(new_data, imported_manifest)
                    # The original .ext may contain an H3 prefix only, and its
                    # mtime is necessarily different after extraction. Compare
                    # the logical H3 source signature before normalizing ids.
                    if relay_meta.get("h3_state", {}).get("manifest_sha256") != state["manifest_sha256"]:
                        new_relay_video.unlink(missing_ok=True)
                        new_relay_sidecar.unlink(missing_ok=True)
                        print("[WARNING] MiniMax H3 Extender: discarded stale RelayVSR from portable project.")

                imported_segments = [dict(x) for x in imported_manifest.get("segments", [])]
                needs_audio_cache = any(
                    isinstance(desc.get("decoded_audio"), dict)
                    and desc["decoded_audio"].get("storage") == "audio_cache"
                    for desc in imported_segments
                )
                if needs_audio_cache:
                    if not new_audio.exists():
                        raise ValueError(
                            "MiniMax H3 Extender Project: decoded audio cache is missing."
                        )
                    required_audio = _decoded_audio_cache_end(imported_segments)
                    if int(new_audio.stat().st_size) < int(required_audio):
                        raise ValueError(
                            "MiniMax H3 Extender Project: decoded audio cache is truncated."
                        )

                # Ref2VA projects retain the portable sequential prefix. FL2VA
                # projects use stable clip ids and therefore filter/reorder the
                # manifest without rewriting the append-only latent bytes.
                if generation_mode == "ref2va" and motion_context and len(imported_manifest.get("segments", [])) > len(clips):
                    imported_manifest = _truncate_chain(
                        new_data, new_manifest, imported_manifest, len(clips)
                    )

                segments = [dict(x) for x in imported_manifest.get("segments", [])]
                if random_access:
                    order = {str(c.get("id")): i for i, c in enumerate(clips)}
                    valid = {str(c.get("id")): bool(c.get("validated", False)) for c in clips}
                    segments = [x for x in segments if str(x.get("clip_id") or "") in order]
                    segments.sort(key=lambda x: order[str(x.get("clip_id"))])
                    for i, desc in enumerate(segments):
                        desc["index"] = i
                        desc["trim_frames"] = 0
                        desc["validated"] = bool(valid.get(str(desc.get("clip_id") or ""), False))
                else:
                    for i, desc in enumerate(segments):
                        desc["validated"] = bool(i < len(clips) and clips[i].get("validated", False))
                imported_manifest = dict(imported_manifest)
                imported_manifest["segments"] = segments
                imported_manifest["final_frame_count"] = _final_frame_count(segments)
                imported_manifest["sequence_mode"] = (
                    "fl2va" if generation_mode == "fl2va"
                    else ("ref2va_independent" if not motion_context else "ref2va")
                )
                imported_manifest["owner_id"] = _project_cache_owner_id(
                    owner_id, generation_mode, motion_context
                )
                imported_manifest["imported_at"] = time.time()
                imported_manifest["updated_at"] = time.time()
                _write_json_atomic(new_manifest, imported_manifest)
                if new_relay_video.exists() and new_relay_sidecar.exists():
                    # Do not rebind if the imported timeline was legitimately
                    # shortened/reordered while normalizing the project.
                    post_import_state = _h3_cache_identity(new_data, imported_manifest)
                    if relay_meta["h3_state"]["manifest_sha256"] != post_import_state["manifest_sha256"]:
                        new_relay_video.unlink(missing_ok=True)
                        new_relay_sidecar.unlink(missing_ok=True)
                    else:
                        relay_meta["h3_state"] = post_import_state
                        relay_meta.pop("h3_original_output", None)
                        _write_json_atomic(new_relay_sidecar, relay_meta)

                if imported_face is not None:
                    from .relayvsr_final import _h3_cache_identity
                    face_state = _h3_cache_identity(new_data, imported_manifest)
                    face_meta = imported_face[1]
                    if face_meta["h3_state"]["manifest_sha256"] == face_state["manifest_sha256"]:
                        face_meta["h3_state"] = face_state
                        _write_json_atomic(new_face_sidecar, face_meta)
                    else:
                        new_face_video.unlink(missing_ok=True)
                        new_face_sidecar.unlink(missing_ok=True)
                        new_relay_video.unlink(missing_ok=True)
                        new_relay_sidecar.unlink(missing_ok=True)

                imported_resolution = _base_resolution_from_manifest(imported_manifest)
                if imported_resolution is not None:
                    extender_payload = project_payload.setdefault("extender", {})
                    resolution = extender_payload.setdefault("resolution", {})
                    if isinstance(resolution, dict):
                        resolution["resolved_width"] = int(imported_resolution["width"])
                        resolution["resolved_height"] = int(imported_resolution["height"])
                        resolution["source"] = "disk_cache"

                # v14.97+ projects optionally preserve the tiny lossless FL2VA
                # continuity PNG+JSON pairs. They are derived caches, but restoring
                # them avoids a whole VideoVAE decode the first time Previous is
                # used after loading a portable project.
                if generation_mode == "fl2va":
                    valid_ids = {
                        str(x.get("clip_id") or "")
                        for x in imported_manifest.get("segments", [])
                        if str(x.get("clip_id") or "")
                    }
                    cache_meta = archive_meta.get("cache", {}) if isinstance(archive_meta.get("cache"), dict) else {}
                    continuity_meta = cache_meta.get("fl2va_continuity", [])
                    if isinstance(continuity_meta, list):
                        for entry_index, entry in enumerate(continuity_meta, start=1):
                            if not isinstance(entry, dict):
                                continue
                            clip_id = str(entry.get("clip_id") or "")
                            if not clip_id or clip_id not in valid_ids:
                                continue
                            png_member = str(entry.get("png") or "")
                            json_member = str(entry.get("meta") or "")
                            if png_member not in names or json_member not in names:
                                continue
                            png_info = zf.getinfo(png_member)
                            json_info = zf.getinfo(json_member)
                            if int(png_info.file_size) > MAX_REF_UPLOAD_BYTES or int(json_info.file_size) > 256 * 1024:
                                raise ValueError(
                                    f"MiniMax H3 Extender Project: continuity cache for {clip_id} is unexpectedly large."
                                )
                            png_path = work_root / f"continuity_{entry_index:04d}.png"
                            json_path = work_root / f"continuity_{entry_index:04d}.json"
                            _zip_copy_member(zf, png_member, png_path)
                            _zip_copy_member(zf, json_member, json_path)

                            # Validate the optional derived cache *before* the
                            # live project cache is replaced. Continuity signatures
                            # intentionally keep the historical SHA256-of-PNG-bytes
                            # scheme so v14.96 caches remain portable/compatible.
                            try:
                                continuity_json = json.loads(json_path.read_text(encoding="utf-8"))
                                if (
                                    int(continuity_json.get("version", 0) or 0) != 2
                                    or str(continuity_json.get("algorithm") or "") != "best_of_last_6"
                                ):
                                    raise ValueError("unsupported continuity metadata")
                                continuity_signature = str(continuity_json.get("signature") or "").lower().strip()
                                archive_signature = str(entry.get("signature") or "").lower().strip()
                                if not re.fullmatch(r"[0-9a-f]{64}", continuity_signature):
                                    raise ValueError("invalid continuity signature")
                                if archive_signature and archive_signature != continuity_signature:
                                    raise ValueError("continuity signature mismatch")
                                with Image.open(png_path) as continuity_image:
                                    continuity_image.verify()
                                if _hash_file(png_path) != continuity_signature:
                                    raise ValueError("continuity image integrity mismatch")
                            except Exception as exc:
                                raise ValueError(
                                    f"MiniMax H3 Extender Project: continuity cache for {clip_id} failed its integrity check."
                                ) from exc
                            continuity_restore.append((clip_id, png_path, json_path))

            cached_count = int(len(imported_manifest.get("segments", []))) if imported_manifest else 0
            # A clip can only remain validated when its physical cached segment is present.
            if random_access:
                cached_ids = {
                    str(x.get("clip_id")) for x in (imported_manifest or {}).get("segments", [])
                    if str(x.get("clip_id") or "")
                }
                for clip_cfg in clips:
                    if str(clip_cfg.get("id")) not in cached_ids:
                        clip_cfg["validated"] = False
            else:
                for i in range(cached_count, len(clips)):
                    clips[i]["validated"] = False
                found_open = False
                for clip_cfg in clips:
                    if found_open:
                        clip_cfg["validated"] = False
                    elif not clip_cfg["validated"]:
                        found_open = True

            normalized_clips_json = _state_json(
                clips,
                project_prompt_pack_signature,
                generation_mode,
                motion_context=motion_context,
                continue_existing_video=continue_source_ref,
                continue_video_resize=(
                    _continue_resize_from_project_payload(project_payload)
                    if continue_source_ref is not None
                    else None
                ),
            )
            extender_payload = project_payload.setdefault("extender", {})
            extender_payload["generation_mode"] = generation_mode
            extender_payload["motion_context"] = bool(motion_context)
            extender_payload["clips_json"] = normalized_clips_json
            extender_payload["clips"] = clips
            settings = extender_payload.setdefault("settings", {})
            if isinstance(settings, dict):
                settings["generation_mode"] = generation_mode
                settings["motion_context"] = bool(motion_context)
                settings["clips_json"] = normalized_clips_json

            _restore_project_generation_seeds(project_payload, imported_manifest)

            restored_relay_present = bool(
                imported_manifest is not None and new_relay_video.exists() and new_relay_sidecar.exists()
            )
            _replace_cache_transaction(
                owner_id,
                new_data if imported_manifest is not None else None,
                new_manifest if imported_manifest is not None else None,
                new_preview if imported_manifest is not None and new_preview.exists() else None,
                new_audio if imported_manifest is not None and new_audio.exists() else None,
                new_final_video_dir=(
                    new_final_video_dir
                    if imported_manifest is not None and new_final_video_dir.exists()
                    else None
                ),
                new_relay_video=(
                    new_relay_video
                    if imported_manifest is not None and new_relay_video.exists()
                    else None
                ),
                new_relay_sidecar=(
                    new_relay_sidecar
                    if imported_manifest is not None and new_relay_sidecar.exists()
                    else None
                ),
                generation_mode=generation_mode,
                motion_context=motion_context,
                new_face_video=new_face_video if new_face_video.exists() else None,
                new_face_sidecar=new_face_sidecar if new_face_sidecar.exists() else None,
            )

            # Portable .ext projects are intentionally single-mode/context. The frontend
            # also resets the inactive card timeline when importing one, so an
            # old cache from the opposite mode must not survive on disk. If it
            # did, a later frontend/default-mode mistake could resurrect a stale
            # preview from a completely different project after F5/restart.
            active_cache_key = (generation_mode, bool(motion_context) if generation_mode == "ref2va" else False)
            inactive_cache_keys = [
                ("ref2va", True),
                ("ref2va", False),
                ("fl2va", False),
            ]
            for inactive_mode, inactive_motion in inactive_cache_keys:
                if (inactive_mode, inactive_motion) == active_cache_key:
                    continue
                try:
                    _replace_cache_transaction(
                        owner_id, generation_mode=inactive_mode, motion_context=inactive_motion
                    )
                except Exception as exc:
                    label = (
                        "ref2va-motion" if inactive_mode == "ref2va" and inactive_motion
                        else ("ref2va-independent" if inactive_mode == "ref2va" else "fl2va")
                    )
                    print(
                        f"[WARNING] MiniMax H3 Extender: could not clear stale {label} "
                        f"cache while loading project: {exc}"
                    )

            if generation_mode == "fl2va" and imported_manifest is not None and continuity_restore:
                target_data, _ = _chain_paths(_fl2va_cache_owner_id(owner_id))
                for clip_id, png_path, json_path in continuity_restore:
                    try:
                        install_fl2va_project_continuity(
                            target_data, clip_id, png_path, json_path
                        )
                    except Exception as exc:
                        # Continuity sidecars are a derived speed cache. Their
                        # failure must never invalidate a project whose primary
                        # latent/PCM cache has already loaded successfully.
                        print(
                            f"[WARNING] MiniMax H3 Extender: could not restore FL2VA continuity cache "
                            f"for {clip_id}: {exc}"
                        )

            loaded_continuity_signatures = {}
            if generation_mode == "fl2va" and imported_manifest is not None:
                target_data, _ = _chain_paths(_fl2va_cache_owner_id(owner_id))
                loaded_continuity_signatures = continuity_signatures_for_segments(
                    target_data, imported_manifest.get("segments", [])
                )

            validated_count = 0
            if imported_manifest is not None:
                if random_access:
                    validated_count = sum(bool(x.get("validated", False)) for x in imported_manifest.get("segments", []))
                else:
                    for desc in imported_manifest.get("segments", []):
                        if not bool(desc.get("validated", False)):
                            break
                        validated_count += 1

            loaded_resolution = _base_resolution_from_manifest(imported_manifest)
            return {
                "project_name": str(archive_meta.get("project_name") or archive_path.stem),
                "project": project_payload,
                "references": {
                    "count": int(_reference_count(imported_refs)),
                    "refs_json": _refs_json(imported_refs),
                },
                "cache": {
                    "present": imported_manifest is not None,
                    "cached_count": cached_count,
                    "validated_count": int(validated_count),
                    "cached_clip_ids": [
                        str(x.get("clip_id")) for x in (imported_manifest or {}).get("segments", [])
                        if str(x.get("clip_id") or "")
                    ],
                    "validated_clip_ids": [
                        str(x.get("clip_id")) for x in (imported_manifest or {}).get("segments", [])
                        if str(x.get("clip_id") or "") and bool(x.get("validated", False))
                    ],
                    "computed_indices": [
                        i for i, x in enumerate((imported_manifest or {}).get("segments", []))
                        if bool(x.get("computed", False)) and not bool(x.get("validated", False))
                    ],
                    "computed_clip_ids": [
                        str(x.get("clip_id")) for x in (imported_manifest or {}).get("segments", [])
                        if str(x.get("clip_id") or "") and bool(x.get("computed", False)) and not bool(x.get("validated", False))
                    ],
                    "checkpoint_active": bool(
                        imported_manifest
                        and (
                            imported_manifest.get("batch_in_progress", False)
                            or imported_manifest.get("batch_interrupted", False)
                        )
                    ),
                    "checkpoint_interrupted": bool(imported_manifest and imported_manifest.get("batch_interrupted", False)),
                    "checkpoint_snapshot_count": int(imported_manifest.get("batch_snapshot_count", 0) or 0) if imported_manifest else 0,
                    "continuity_signatures": loaded_continuity_signatures,
                    "frame_count": int(imported_manifest.get("final_frame_count", 0)) if imported_manifest else 0,
                    "resolved_width": int(loaded_resolution["width"]) if loaded_resolution else 0,
                    "resolved_height": int(loaded_resolution["height"]) if loaded_resolution else 0,
                    "relayvsr_x2_present": restored_relay_present,
                },
            }
    finally:
        shutil.rmtree(work_root, ignore_errors=True)



PROJECT_SETTING_NAMES = (
    "run_mode", "width", "height", "ref_image_size", "steps", "sampler_name",
    "scheduler", "denoise", "refine_enabled", "refine_scale", "refine_steps", "refine_denoise",
    "context_length", "audio_context_length", "clips_json",
    "resolution_mode", "megapixels", "refs_json", "generation_mode", "motion_context",
)


class _FaceRefineRuntimeCache(dict):
    """Existing disk-cache handle plus non-serialized, live model references.

    Dict entries remain the original JSON-compatible metadata. The references
    live only as attributes of this ComfyUI output, never in the manifest or
    project snapshot, and require no extra model clone or global registry.
    """
    __slots__ = ("_face_refine_refs", "_face_refine_lease")

    @property
    def face_refine_runtime(self):
        lease = getattr(self, "_face_refine_lease", None)
        if lease and lease["values"]:
            return lease["values"]
        return tuple(ref() if ref is not None else None
                     for ref in getattr(self, "_face_refine_refs", (None, None)))

    @face_refine_runtime.setter
    def face_refine_runtime(self, values):
        import weakref
        # Never pin upstream model/CLIP in an otherwise small output cache.
        refs = []
        for value in values:
            try:
                refs.append(weakref.ref(value) if value is not None else None)
            except TypeError:
                refs.append(None)  # No strong-reference fallback.
        self._face_refine_refs = tuple(refs)

    def release_face_refine_runtime(self, final_id=None):
        lease = getattr(self, "_face_refine_lease", None)
        if lease is not None:
            if final_id is None:
                lease["consumers"].clear()
            else:
                lease["consumers"].discard(str(final_id))
            if not lease["consumers"]:
                lease["values"] = ()


def _carry_face_refine_runtime(function):
    """Attach the active upstream MODEL and CLIP after all three mode paths.

    Carry weak references when FaceRefine is OFF. An ON prompt holds a
    temporary lease until the connected Final Decode consumes it.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = bound.arguments
        consumers = set()
        if inputs.get("prompt"):
            from .face_refine_delivery import capture_scope, prompt_face_consumers
            consumers = prompt_face_consumers(inputs["prompt"], inputs.get("unique_id"))
            with capture_scope(bool(consumers)):
                result = function(*args, **kwargs)
        else:
            result = function(*args, **kwargs)
        cache = result["result"][0]
        if not isinstance(cache, dict):
            return result
        mode = _normalize_generation_mode(inputs.get("generation_mode", "ref2va"))
        active_model = (inputs.get("kwargs", {}).get("fl2va_model")
                        if mode == "fl2va" else inputs.get("model"))
        handle = _FaceRefineRuntimeCache(cache)
        handle.face_refine_runtime = (active_model, inputs.get("clip"))
        if consumers:
            handle._face_refine_lease = {"values": (active_model, inputs.get("clip")), "consumers": consumers}
        result = dict(result)
        result["result"] = (handle, *result["result"][1:])
        return result

    return wrapped


def _capture_full_batch_project(function):
    """Carry small, executed project metadata with the cache, never model tensors.

    Capture after execution so imported prompt/ref packs are reflected. This
    metadata also survives ComfyUI reusing a cached Extender output.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = bound.arguments
        result = function(*args, **kwargs)
        if str(inputs.get("run_mode")) != "full_batch":
            return result
        cache = result["result"][0]
        if not isinstance(cache, dict):
            return result
        state = result["ui"]["h3_extender_state"][0]
        settings = {name: copy.deepcopy(inputs[name]) for name in PROJECT_SETTING_NAMES if name in inputs}
        settings["clips_json"] = state["clips_json"]
        if state.get("refs_json") is not None:
            settings["refs_json"] = state["refs_json"]
        # The Auto width/height widgets mirror the generated canvas. The UI
        # serializes its separate Manual fallback with this exact queued job.
        try:
            submitted = json.loads(inputs.get("clips_json") or "{}")
            manual = submitted.get("project_manual_resolution", {})
            manual_canvas = _validated_manual_canvas(manual)
            if manual_canvas is not None:
                settings["width"], settings["height"] = manual_canvas
        except (ValueError, TypeError, AttributeError):
            pass  # Legacy/API jobs retain their supplied width/height fallback.
        mode = str(state.get("generation_mode") or settings["generation_mode"])
        owner = str(inputs.get("unique_id") if inputs.get("unique_id") is not None else "h3_extender")
        project = {
            "schema_version": 2,
            "extender": {
                "class_name": "MiniMaxH3Extender",
                "generation_mode": mode,
                "motion_context": bool(settings.get("motion_context", True)),
                "settings": settings,
                "clips_json": state["clips_json"],
                "refs_json": settings.get("refs_json"),
                "resolution": {
                    "mode": settings["resolution_mode"],
                    "megapixels": settings["megapixels"],
                    "manual_width": settings["width"],
                    "manual_height": settings["height"],
                    "resolved_width": state["resolved_width"],
                    "resolved_height": state["resolved_height"],
                    "guide_ref": state.get("resolution_guide", ""),
                    "fallback": bool(state.get("resolution_fallback", False)),
                },
            },
        }
        # Copy the handle rather than attaching metadata to shared cached output.
        cache = dict(cache)
        cache["project_snapshot"] = {"owner_id": owner, "project": project}
        result = dict(result)
        result["result"] = (cache, *result["result"][1:])
        return result

    return wrapped


def _auto_save_full_batch_project(cache, output_path, final_id, settings, clip_count, frame_count):
    """Write the portable archive synchronously before the next job can run."""
    snapshot = cache.get("project_snapshot")
    if not isinstance(snapshot, dict):
        raise ValueError("Project information is unavailable. Run the Extender with this version before using Auto Save Project.")
    payload = copy.deepcopy(snapshot["project"])
    expected_clips = len(_clips_from_project_payload(payload))
    if int(clip_count) != expected_clips:
        raise ValueError(f"Batch is incomplete ({clip_count}/{expected_clips} clips); project was not auto-saved.")
    payload["final_decode"] = {
        "class_name": "MiniMaxH3MotionContextDiskFinalDecode",
        "node_id": str(final_id or ""),
        "settings": copy.deepcopy(settings),
        "preview": {"available": True, "clip_count": int(clip_count), "frame_count": int(frame_count)},
    }
    destination = Path(output_path).with_suffix(".ext")
    if destination.exists():
        raise FileExistsError(f"Project already exists: {destination.name}")
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        metadata = _build_project_archive(snapshot["owner_id"], destination.name, payload, temporary)
        if not metadata["cache"]["present"] or metadata["cache"]["clip_count"] != expected_clips:
            raise IOError("Project cache does not match the completed batch.")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return str(destination)


class MiniMaxH3Extender:
    @classmethod
    def INPUT_TYPES(cls):
        sampler_names = list(comfy.samplers.SAMPLER_NAMES)
        scheduler_names = list(comfy.samplers.SCHEDULER_NAMES)
        default_sampler = "euler" if "euler" in sampler_names else sampler_names[0]
        default_scheduler = "simple" if "simple" in scheduler_names else scheduler_names[0]

        required = {
            "model": (
                "MODEL",
                {
                    "lazy": True,
                    "tooltip": "MiniMax H3 Ref2VA model. Evaluated only while MODE is REF2VA.",
                },
            ),
            "clip": ("CLIP",),
            "vae": ("VAE",),
            "run_mode": (["clip_by_clip", "full_batch"], {"default": "clip_by_clip"}),
            "width": (
                "INT",
                {
                    "default": 896, "min": 32, "max": 4096, "step": 32,
                    "tooltip": "Manual resolution width, also used as Auto fallback when no internal image reference is loaded.",
                },
            ),
            "height": (
                "INT",
                {
                    "default": 576, "min": 32, "max": 4096, "step": 32,
                    "tooltip": "Manual resolution height, also used as Auto fallback when no internal image reference is loaded.",
                },
            ),
            "ref_image_size": (["match", "max"], {"default": "match"}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 10000, "step": 1}),
            "sampler_name": (sampler_names, {"default": default_sampler}),
            "scheduler": (scheduler_names, {"default": default_scheduler}),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01}),
            "context_length": (["22", "5", "39", "56"], {"default": "22"}),
            "audio_context_length": ("INT", {"default": 0, "min": 0, "max": 240, "step": 1}),
            "clips_json": (
                "STRING",
                {
                    "default": _state_json([_default_clip(0)]),
                    "multiline": True,
                },
            ),
            # Keep these AFTER clips_json so pre-v14.25 workflow widget arrays
            # keep their original positional mapping. The frontend migrates old
            # workflows/projects to Manual mode on load.
            "resolution_mode": (
                ["auto_from_ref", "manual"],
                {
                    "default": "auto_from_ref",
                    "tooltip": "Auto uses internal Ref 1 as the aspect-ratio guide; with no internal image references it falls back to width/height.",
                },
            ),
            "megapixels": (
                "FLOAT",
                {
                    "default": DEFAULT_MEGAPIXELS, "min": 0.01, "max": 16.0, "step": 0.01,
                    "tooltip": "Target total pixels for Auto resolution. Auto and Manual canvases use the MiniMax H3 32-pixel grid; Auto snaps downward without exceeding the requested pixel budget.",
                },
            ),
            # Internal image-reference manager state. Appended after the v14.25
            # widgets so older positional workflow widget arrays keep mapping.
            "refs_json": (
                "STRING",
                {
                    "default": _refs_json(_empty_refs()),
                    "multiline": True,
                },
            ),
            # Appended after every legacy widget so old positional workflow
            # arrays continue to map exactly as before. The frontend presents
            # this as the REF2VA / FL2VA mode button.
            "generation_mode": (
                ["ref2va", "fl2va"],
                {"default": "ref2va"},
            ),
            # Appended after every legacy widget. The frontend hides this native
            # boolean and exposes a compact Ref2VA-only MOTION toggle.
            "motion_context": (
                "BOOLEAN",
                {"default": True, "tooltip": "Ref2VA only: chain clips with Motion Context. Disable for independent random-access clips."},
            ),
            "refine_enabled": (
                "BOOLEAN",
                {"default": False, "tooltip": "Direct latent upscale/refine mode. Changing this setting invalidates generated clips."},
            ),
            "refine_scale": (
                "FLOAT",
                {"default": 1.5, "min": 1.0, "max": 2.0, "step": 0.05},
            ),
            "refine_steps": (
                "INT",
                {"default": 4, "min": 1, "max": 100, "step": 1},
            ),
            "refine_denoise": (
                "FLOAT",
                {"default": 0.30, "min": 0.01, "max": 1.0, "step": 0.01},
            ),
        }

        # Audio and video references remain external sockets. Image refs continue
        # to be owned by the Extender's internal manager; ref_pack is only an
        # optional import path that writes external IMAGEs into those same
        # stable slots.
        optional = {
            "fl2va_model": (
                "MODEL",
                {
                    "forceInput": True,
                    "lazy": True,
                    "tooltip": "Optional MiniMax H3 FL2VA model. Evaluated only while MODE is FL2VA.",
                },
            ),
            "audio_vae": ("VAE", {"forceInput": True}),
            "ref_audio": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Legacy alias of ref_audio_1. Kept for older workflows; new workflows should prefer ref_audio_1..ref_audio_3.",
                },
            ),
            "ref_audio_1": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Optional MiniMax H3 standalone reference audio 1. Up to three standalone audio references are supported.",
                },
            ),
            "ref_audio_2": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Optional MiniMax H3 standalone reference audio 2.",
                },
            ),
            "ref_audio_3": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Optional MiniMax H3 standalone reference audio 3.",
                },
            ),
            "ref_video_1": (
                "IMAGE",
                {
                    "forceInput": True,
                    "tooltip": "Optional MiniMax H3 reference video 1 as an IMAGE frame batch. H3 expects 24 fps; use ref_video_fps_1 when the source batch came from another frame rate. Use <Video 1> in prompts.",
                },
            ),
            "ref_video_fps_1": (
                "FLOAT",
                {
                    "forceInput": True,
                    "tooltip": "Optional source FPS from Get Video Components for ref_video_1. When disconnected the Extender assumes the IMAGE batch is already 24 fps.",
                },
            ),
            "ref_video_audio_1": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Optional soundtrack of ref_video_1.",
                },
            ),
            "ref_video_2": (
                "IMAGE",
                {
                    "forceInput": True,
                    "tooltip": "Optional MiniMax H3 reference video 2 as an IMAGE frame batch. H3 expects 24 fps; use ref_video_fps_2 when the source batch came from another frame rate. Use <Video 2> in prompts.",
                },
            ),
            "ref_video_fps_2": (
                "FLOAT",
                {
                    "forceInput": True,
                    "tooltip": "Optional source FPS from Get Video Components for ref_video_2. When disconnected the Extender assumes the IMAGE batch is already 24 fps.",
                },
            ),
            "ref_video_audio_2": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Optional soundtrack of ref_video_2.",
                },
            ),
            "ref_video_3": (
                "IMAGE",
                {
                    "forceInput": True,
                    "tooltip": "Optional MiniMax H3 reference video 3 as an IMAGE frame batch. H3 expects 24 fps; use ref_video_fps_3 when the source batch came from another frame rate. Use <Video 3> in prompts.",
                },
            ),
            "ref_video_fps_3": (
                "FLOAT",
                {
                    "forceInput": True,
                    "tooltip": "Optional source FPS from Get Video Components for ref_video_3. When disconnected the Extender assumes the IMAGE batch is already 24 fps.",
                },
            ),
            "ref_video_audio_3": (
                "AUDIO",
                {
                    "forceInput": True,
                    "tooltip": "Optional soundtrack of ref_video_3.",
                },
            ),
            # Keep the existing v2.8.5 optional-input order unchanged.
            "ref_pack": (
                REF_PACK_TYPE,
                {
                    "tooltip": "Optional external image-reference pack. Connected Ref N slots are imported into the matching internal Ref N slots on Queue; empty slots leave internal references untouched."
                },
            ),
            "prompt_pack": (
                PROMPT_PACK_TYPE,
                {
                    "tooltip": "Optional external prompt pack. New/changed packs are imported into the normal clip textareas and synchronize the clip count."
                },
            ),
            "sigmas": (
                "SIGMAS",
                {
                    "tooltip": "Optional external SIGMAS schedule. When connected, steps/scheduler are ignored; connect the matching patched MODEL upstream."
                },
            ),
            # v2.9.0 appends its new socket after every pre-existing optional input
            # so saved v2.8.5 target_slot indexes remain unchanged.
            "continue_existing_video": (
                "VIDEO",
                {
                    "forceInput": True,
                    "tooltip": "Optional existing source video to continue as locked Clip 0. Use a native file-backed Load Video output; choose the working resize on the Clip 0 card.",
                },
            ),
        }

        return {
            "required": required,
            "optional": optional,
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"},
        }

    RETURN_TYPES = (CACHE_TYPE, "INT", "INT", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = (
        "cache",
        "clip_count",
        "validated_count",
        "status",
        "cache_size_mb",
        "build",
    )
    FUNCTION = "extend"
    CATEGORY = "MiniMax H3"
    OUTPUT_NODE = False

    @classmethod
    def check_lazy_status(
        cls,
        generation_mode="ref2va",
        model=_LAZY_UNCONNECTED,
        fl2va_model=_LAZY_UNCONNECTED,
        **_,
    ):
        """Evaluate only the H3 checkpoint required by the active mode.

        Ref2VA and FL2VA are separate ~23 GB checkpoints. Without lazy model
        inputs ComfyUI resolves both upstream loaders before ``extend`` runs,
        even though only one model is sampled. The mode widget is non-lazy, so
        it is already available here and can select the sole dependency.
        """
        mode = _normalize_generation_mode(generation_mode)
        name = "fl2va_model" if mode == "fl2va" else "model"
        value = fl2va_model if mode == "fl2va" else model

        # Optional FL2VA socket may genuinely be empty. In that case do not
        # request the inactive Ref2VA model as a fallback: execution will emit
        # the existing clear "fl2va_model required" error instead.
        if value is _LAZY_UNCONNECTED:
            return []
        return [name] if value is None else []

    def _extend_fl2va(
        self,
        *,
        owner,
        clips,
        active_prompt_pack_signature,
        prompt_pack_imported,
        external_prompt_pack,
        model,
        fl2va_model,
        clip,
        vae,
        audio_vae,
        run_mode,
        width,
        height,
        steps,
        sampler_name,
        scheduler,
        denoise,
        resolution_mode,
        megapixels,
        export_profile,
        context_length,
        audio_context_length,
        continue_existing_video=None,
        continue_video_resize=None,
        sigmas=None,
        refine_enabled=False,
        refine_scale=1.5,
        refine_steps=4,
        refine_denoise=0.30,
    ):
        if fl2va_model is None:
            raise ValueError(
                "MiniMax H3 Extender: FL2VA mode requires the fl2va_model input."
            )

        sample_sigmas = _resolve_sample_sigmas(sigmas, denoise)

        clip_ids = [str(cfg.get("id") or f"clip_{i + 1}") for i, cfg in enumerate(clips)]
        data_path, manifest_path, manifest = sync_fl2va_manifest(owner, FPS, clip_ids)
        manifest, source_meta, source_resolution, target_resize_mode, source_working_changed = (
            _prepare_continue_source_random_access(
                data_path,
                manifest_path,
                manifest,
                clips,
                continue_existing_video,
                continue_video_resize,
                sequence_mode="fl2va",
                owner=owner,
            )
        )

        # FL2VA Auto resolution uses the first available card keyframe as its
        # aspect-ratio guide only when Clip 0 is absent. With Clip 0 connected,
        # the card's working resize is the project geometry for every plan.
        frame_guides = []
        for cfg in clips:
            if cfg.get("first_frame") is not None:
                frame_guides.append(cfg.get("first_frame"))
            elif cfg.get("last_frame") is not None:
                frame_guides.append(cfg.get("last_frame"))
            else:
                first_guide = next(
                    (g.get("frame") for g in (cfg.get("guides") or []) if isinstance(g, dict) and g.get("frame") is not None),
                    None,
                )
                if first_guide is not None:
                    frame_guides.append(first_guide)
        requested_resolution = (
            dict(source_resolution)
            if source_resolution is not None
            else _resolve_generation_resolution(
                resolution_mode, megapixels, width, height, frame_guides
            )
        )
        resolution = dict(requested_resolution)
        resolution["requested_width"] = int(requested_resolution["width"])
        resolution["requested_height"] = int(requested_resolution["height"])
        resolution["cache_reset"] = bool(source_working_changed)
        resolved_width = int(resolution["width"])
        resolved_height = int(resolution["height"])

        cache_resolution = _resolution_from_manifest(manifest)
        previous_cache_resolution = None
        expected_cache_width, expected_cache_height = (
            target_dimensions(resolved_width, resolved_height, refine_scale)
            if refine_enabled else (resolved_width, resolved_height)
        )
        refine_payload = _refine_settings_payload(
            refine_enabled, refine_scale, refine_steps, refine_denoise, sigmas
        )
        if manifest.get("segments"):
            geometry_changed = bool(
                cache_resolution is None
                or int(cache_resolution["width"]) != int(expected_cache_width)
                or int(cache_resolution["height"]) != int(expected_cache_height)
            )
            settings_changed = _refine_settings_changed(manifest, refine_payload)
            if geometry_changed or settings_changed:
                previous_cache_resolution = dict(cache_resolution) if cache_resolution else None
                data_path, manifest_path, manifest = drop_fl2va_cached_ids(
                    owner, FPS, clip_ids, clip_ids
                )
                for cfg in clips:
                    cfg["validated"] = False
                resolution["cache_reset"] = True

        if prompt_pack_imported and external_prompt_pack is not None:
            imported_json = _state_json(
                clips,
                active_prompt_pack_signature,
                "fl2va",
                motion_context=False,
                continue_existing_video=continue_existing_video,
                continue_video_resize=(continue_video_resize if continue_existing_video is not None else None),
            )
            _send_extender_prompt_pack_import(
                owner,
                imported_json,
                len(external_prompt_pack.get("prompts") or []),
                external_prompt_pack.get("source") or "External prompt pack",
            )

        # Re-sync after a possible geometry reset. The manifest follows stable
        # card ids, which is what makes insert/remove/reorder independent of the
        # physical append-only latent file.
        data_path, manifest_path, manifest = sync_fl2va_manifest(owner, FPS, clip_ids)
        manifest = dict(manifest)
        manifest["refine_mode"] = dict(refine_payload)
        manifest["base_resolution"] = {"width": resolved_width, "height": resolved_height}
        manifest["updated_at"] = time.time()
        _write_json_atomic(manifest_path, manifest)
        manifest, active_export_profile = _pin_full_batch_export_profile(
            manifest_path, manifest, run_mode, export_profile
        )
        clear_full_batch_interrupt(owner, "fl2va")
        manifest, _resume_checkpoint = _begin_batch_checkpoint(
            manifest_path, manifest, run_mode
        )
        cached_ids = cached_fl2va_ids(manifest)
        generated = []
        statuses = []
        previous_handle = None
        interrupted = False
        interrupted_after = 0

        if str(run_mode) == "full_batch":
            _LOG.info(
                "H3 Full Batch FL2VA start: validated=%s cached_ids=%s",
                [bool(c.get("validated", False)) for c in clips],
                sorted(str(x) for x in cached_ids),
            )

        def _dependent_indices(after_index):
            out = []
            for dep_i in range(int(after_index) + 1, len(clips)):
                if str(clips[dep_i].get("first_source") or "manual") != "previous_clip":
                    break
                out.append(dep_i)
            return out

        def _drop_stale_indices(indices):
            nonlocal data_path, manifest_path, manifest, cached_ids
            unique = sorted({int(x) for x in indices if 0 <= int(x) < len(clips)})
            if not unique:
                return
            stale_ids = []
            for dep_i in unique:
                clips[dep_i]["validated"] = False
                stale_ids.append(clip_ids[dep_i])
            data_path, manifest_path, manifest = drop_fl2va_cached_ids(
                owner, FPS, clip_ids, stale_ids
            )
            cached_ids = cached_fl2va_ids(manifest)

        for i, cfg in enumerate(clips):
            # A request can arrive immediately after the previous clip emitted
            # its COMPLETE event. Check again before preparing the next card so
            # "Interrupt" never starts one extra expensive sample by accident.
            if (
                str(run_mode) == "full_batch"
                and i > 0
                and full_batch_interrupt_requested(owner, "fl2va", consume=True)
            ):
                interrupted = True
                interrupted_after = i
                break

            clip_id = clip_ids[i]
            first_source = (
                "previous_clip"
                if str(cfg.get("first_source") or "manual").lower().strip() == "previous_clip" and i > 0
                else "manual"
            )
            cfg["first_source"] = first_source
            current_desc = next(
                (dict(x) for x in manifest.get("segments", []) if str(x.get("clip_id") or "") == clip_id),
                None,
            )
            cached = clip_id in cached_ids

            first_frame = None
            dependency_meta = {"first_source": first_source}
            if first_source == "previous_clip":
                previous_clip_id = clip_ids[i - 1]
                first_frame, previous_signature = resolve_fl2va_previous_frame(
                    owner, FPS, clip_ids, previous_clip_id, vae
                )
                dependency_meta.update({
                    "previous_clip_id": previous_clip_id,
                    "previous_frame_signature": previous_signature,
                })

            # A cached plan linked to the previous final frame is valid only while
            # it still points to the same predecessor and the same generated pixels.
            # This also catches insert/remove/reorder operations across saved workflows.
            stale_dependency = False
            if cached and current_desc is not None:
                stored_source = str(current_desc.get("first_source") or "manual")
                if stored_source != first_source:
                    stale_dependency = True
                elif first_source == "previous_clip":
                    stale_dependency = (
                        str(current_desc.get("previous_clip_id") or "") != str(dependency_meta["previous_clip_id"])
                        or str(current_desc.get("previous_frame_signature") or "") != str(dependency_meta["previous_frame_signature"])
                    )
            if stale_dependency:
                stale_indices = [i] + _dependent_indices(i)
                locked = [idx for idx in stale_indices if bool(clips[idx].get("validated", False))]
                if locked:
                    if first_frame is not None:
                        del first_frame
                    labels = ", ".join(str(idx + 1) for idx in locked)
                    raise RuntimeError(
                        "MiniMax H3 Extender: FL2VA Previous dependency changed for "
                        f"Validated clip(s) {labels}. Refusing to invalidate or rerender "
                        "a validated clip automatically. Uncheck Validated explicitly on "
                        "the affected clip(s) before rerunning."
                    )
                _drop_stale_indices(stale_indices)
                current_desc = None
                cached = False

            if bool(cfg.get("validated", False)):
                if not cached or current_desc is None:
                    if first_frame is not None:
                        del first_frame
                    raise RuntimeError(
                        f"MiniMax H3 Extender: FL2VA clip {i + 1} is marked Validated "
                        "but its plan cache is missing. Refusing to rerender a validated clip. "
                        "Uncheck Validated explicitly if you want this clip rendered again."
                    )
                _LOG.info(
                    "H3 validated hard-skip: FL2VA clip %d exists on disk; sampler forbidden",
                    i + 1,
                )
                if first_frame is not None:
                    del first_frame
                continue

            if (
                str(run_mode) == "full_batch"
                and cached
                and current_desc is not None
                and bool(current_desc.get("computed", False))
                and not bool(current_desc.get("validated", False))
            ):
                _LOG.info(
                    "H3 COMPUTED hard-reuse: FL2VA clip %d exists on disk; sampler forbidden",
                    i + 1,
                )
                _send_extender_progress(
                    owner, i, len(clips), "sampling",
                    f"Checking FL2VA checkpoint {i + 1}/{len(clips)}",
                )
                manifest, _cache_info = cache_full_batch_fl2va_plan(
                    owner, float(FPS), clip_ids, clip_id, vae, audio_vae=audio_vae,
                    export_profile=active_export_profile,
                    color_adjustment=cfg.get("color_adjustment"),
                    handoff_enabled=(
                        i + 1 < len(clips)
                        and str(clips[i + 1].get("first_source") or "manual") == "previous_clip"
                    ),
                )
                statuses.append(f"FL2VA clip {i + 1} resumed from checkpoint")
                _cleanup_full_batch_aimdo_between_clips("FL2VA", i)
                if first_frame is not None:
                    del first_frame
                continue

            if bool(cfg.get("validated", False)):
                raise RuntimeError(
                    f"MiniMax H3 Extender invariant: FL2VA clip {i + 1} reached the sampler path while Validated."
                )

            # Rerendering this plan changes the actual frame inherited by every
            # consecutive Previous-linked follower. A Validated follower is a
            # hard user lock: never clear it after sampling behind the user's
            # back. Require explicit de-validation before the upstream rerender.
            dependent = _dependent_indices(i)
            locked_dependents = [
                idx for idx in dependent if bool(clips[idx].get("validated", False))
            ]
            if locked_dependents:
                if first_frame is not None:
                    del first_frame
                labels = ", ".join(str(idx + 1) for idx in locked_dependents)
                raise RuntimeError(
                    f"MiniMax H3 Extender: rerendering FL2VA clip {i + 1} would invalidate "
                    f"Validated Previous-linked clip(s) {labels}. Refusing to rerender. "
                    "Uncheck Validated explicitly on the affected dependent clip(s) first."
                )

            _send_extender_progress(
                owner, i, len(clips), "preparing",
                f"Preparing FL2VA clip {i + 1}/{len(clips)}",
            )
            frame_count = _duration_to_frames(cfg["duration"])
            first_desc = cfg.get("first_frame")
            last_desc = cfg.get("last_frame")
            if i == 0 and source_meta is not None:
                # Clip 0 already defines the complete beginning of the first
                # FL2VA plan through a multi-frame head guide. A manual First
                # frame at index 0 would be a competing anchor, so it is ignored
                # only for this first continued plan.
                first_frame = None
            elif first_source == "manual":
                first_frame = _load_reference_tensor(first_desc) if first_desc is not None else None
            last_frame = _load_reference_tensor(last_desc) if last_desc is not None else None
            guide_frames = []
            for guide_cfg in cfg.get("guides") or []:
                if not isinstance(guide_cfg, dict):
                    continue
                guide_desc = guide_cfg.get("frame")
                if guide_desc is None:
                    continue
                guide_frames.append({
                    "frame": _load_reference_tensor(guide_desc),
                    "frame_idx": int(guide_cfg.get("frame_idx", 0) or 0),
                })

            clip_model, clip_text_encoder = _apply_per_clip_loras(
                self, fl2va_model, clip, cfg.get("loras"), i
            )
            positive, latent = make_fl2va_conditioning(
                clip_text_encoder,
                vae,
                cfg.get("prompt", ""),
                resolved_width,
                resolved_height,
                frame_count,
                first_frame=first_frame,
                last_frame=last_frame,
                guide_frames=guide_frames,
            )

            first_visible_offset = 0
            if i == 0 and source_meta is not None:
                _send_extender_progress(
                    owner, i, len(clips), "preparing", "Encoding Clip 0 head guide",
                )
                source_context, source_guide_latent = _build_continue_context_latent(
                    vae,
                    audio_vae,
                    data_path,
                    source_meta,
                    int(context_length),
                    int(audio_context_length),
                )
                base_positive = positive
                motion = MiniMaxH3MotionContextRAM()
                motion_positive, source_trim, _, audio_tokens, _ = motion.apply(
                    positive,
                    latent,
                    source_context,
                    str(context_length),
                    int(audio_context_length),
                )
                positive = _continue_head_guide_conditioning(
                    base_positive,
                    motion_positive,
                    source_guide_latent,
                )
                first_visible_offset = int(source_trim)
                _LOG.info(
                    "MiniMax H3 Extender: Clip 0 -> Clip 1 (FL2VA) uses one %d-frame "
                    "head guide at frame 0; preserved %d audio latent steps; trim=%d",
                    int(source_trim), int(audio_tokens), int(source_trim),
                )
                del source_context, source_guide_latent, motion_positive, base_positive, motion

            _send_extender_progress(
                owner, i, len(clips), "sampling",
                f"Rendering FL2VA clip {i + 1}/{len(clips)}",
            )
            sampled = _sample_h3(
                clip_model, positive, latent, cfg["seed"],
                str(sampler_name), str(scheduler), int(steps), float(denoise),
                sigmas=sample_sigmas,
            )
            if refine_enabled:
                first_pass = sampled
                sampled, _refine_w, _refine_h = _refine_fl2va_sample(
                    owner=owner, clip_index=i, clip_count=len(clips), sampled=first_pass,
                    clip_model=clip_model, clip_text_encoder=clip_text_encoder, vae=vae,
                    prompt=cfg.get("prompt", ""), frame_count=frame_count,
                    first_frame=first_frame, last_frame=last_frame, guide_frames=guide_frames,
                    seed=cfg["seed"], sampler_name=str(sampler_name), scheduler=str(scheduler),
                    refine_scale=refine_scale, refine_steps=refine_steps, refine_denoise=refine_denoise,
                    external_sigmas=sigmas,
                )
                del first_pass
            (
                previous_handle,
                _proxy,
                manifest,
                cache_status,
                _cache_mb,
            ) = store_fl2va_segment(
                owner,
                float(FPS),
                clip_ids,
                i,
                clip_id,
                sampled,
                validated=False,
                run_mode=str(run_mode),
                dependency_meta=dependency_meta,
                computed=(str(run_mode) == "full_batch"),
                generation_seed=cfg["seed"],
                first_visible_offset=int(first_visible_offset),
            )
            statuses.append(cache_status)
            cached_ids.add(clip_id)
            generated.append(i)
            cfg["validated"] = False

            # Sampling is safely persisted now. Release the large generation
            # tensors before staging VideoVAE for the resumable decoded cache.
            del sampled, positive, latent, clip_model, clip_text_encoder
            if first_frame is not None:
                del first_frame
            if last_frame is not None:
                del last_frame
            for guide_item in guide_frames:
                guide_tensor = guide_item.get("frame") if isinstance(guide_item, dict) else None
                if guide_tensor is not None:
                    del guide_tensor
            guide_frames.clear()

            if str(run_mode) == "full_batch":
                _send_extender_progress(
                    owner, i, len(clips), "sampling",
                    f"Caching FL2VA clip {i + 1}/{len(clips)}",
                )
                manifest, _cache_info = cache_full_batch_fl2va_plan(
                    owner, float(FPS), clip_ids, clip_id, vae, audio_vae=audio_vae,
                    export_profile=active_export_profile,
                    color_adjustment=cfg.get("color_adjustment"),
                    handoff_enabled=(
                        i + 1 < len(clips)
                        and str(clips[i + 1].get("first_source") or "manual") == "previous_clip"
                    ),
                )

            # Rerendering an upstream plan changes the real image used by every
            # consecutive Previous-linked follower. Their latent caches are now
            # stale, while the first following manual plan remains independent.
            dependent = _dependent_indices(i)
            if dependent:
                _drop_stale_indices(dependent)

            if str(run_mode) == "full_batch":
                _cleanup_full_batch_aimdo_between_clips("FL2VA", i)

            _send_extender_progress(
                owner, i, len(clips), "complete",
                f"FL2VA clip {i + 1}/{len(clips)} complete",
            )

            if (
                str(run_mode) == "full_batch"
                and full_batch_interrupt_requested(owner, "fl2va", consume=True)
            ):
                interrupted = True
                interrupted_after = i + 1
                break

            if str(run_mode) == "clip_by_clip":
                break

        validation_by_id = {
            clip_ids[i]: bool(cfg.get("validated", False))
            for i, cfg in enumerate(clips)
        }
        previous_handle, final_manifest = set_fl2va_validation(
            owner, FPS, clip_ids, validation_by_id, run_mode=str(run_mode)
        )
        previous_handle = dict(previous_handle)
        previous_handle["project_total_clips"] = int(len(clips))

        if str(run_mode) == "full_batch":
            if interrupted:
                final_manifest = _interrupt_batch_checkpoint(
                    manifest_path,
                    final_manifest,
                    interrupted_after,
                    len(clips),
                )
                previous_handle = dict(previous_handle)
                previous_handle["interrupted"] = True
                previous_handle["snapshot_count"] = int(interrupted_after)
                previous_handle["project_total_clips"] = int(len(clips))
                previous_handle["status"] = f"interrupted after clip {int(interrupted_after)}"
            else:
                final_manifest = _finish_batch_checkpoint(manifest_path, final_manifest)

        # Keep per-plan color metadata aligned by stable clip id.
        color_segments = [dict(x) for x in final_manifest.get("segments", [])]
        clip_by_id = {clip_ids[i]: clips[i] for i in range(len(clips))}
        color_changed = False
        for idx, desc in enumerate(color_segments):
            cfg = clip_by_id.get(str(desc.get("clip_id") or ""))
            if cfg is None:
                continue
            wanted = _normalize_color_adjustment(cfg.get("color_adjustment"))
            if desc.get("color_adjustment") != wanted:
                desc["color_adjustment"] = wanted
                desc["final_video_dirty"] = True
                color_segments[idx] = desc
                color_changed = True
        if color_changed:
            final_manifest = dict(final_manifest)
            final_manifest["segments"] = color_segments
            final_manifest["updated_at"] = time.time()
            _write_json_atomic(manifest_path, final_manifest)

        cached_ids = cached_fl2va_ids(final_manifest)
        validated_ids = {
            str(x.get("clip_id"))
            for x in final_manifest.get("segments", [])
            if bool(x.get("validated", False)) and str(x.get("clip_id") or "")
        }
        cached_count = len(cached_ids)
        validated_count = len(validated_ids)
        computed_clip_ids = _fl2va_computed_ids(final_manifest)
        continuity_signatures = continuity_signatures_for_segments(
            data_path, final_manifest.get("segments", [])
        )
        normalized_json = _state_json(
            clips,
            active_prompt_pack_signature,
            "fl2va",
            motion_context=False,
            continue_existing_video=continue_existing_video,
            continue_video_resize=(continue_video_resize if continue_existing_video is not None else None),
        )

        if resolution.get("mode") == "source_video":
            resize_label = str(resolution.get("source_resize_mode") or target_resize_mode or "original")
            resolution_text = f"{resolved_width}x{resolved_height} from Clip 0 ({resize_label} resize)"
        elif resolution.get("mode") == "auto_from_ref" and frame_guides:
            resolution_text = (
                f"{resolved_width}x{resolved_height} from FL keyframe "
                f"@ {float(resolution['megapixels']):.2f}MP"
            )
        elif resolution.get("fallback"):
            resolution_text = f"{resolved_width}x{resolved_height} manual fallback (no FL keyframe)"
        else:
            resolution_text = f"{resolved_width}x{resolved_height} manual"
        if resolution.get("cache_reset") and previous_cache_resolution:
            resolution_text += (
                f" | resolution changed from "
                f"{int(previous_cache_resolution['width'])}x{int(previous_cache_resolution['height'])}: FL cache restarted"
            )

        status = (
            f"FL2VA {str(run_mode)} | {resolution_text} | "
            f"cached {cached_count}/{len(clips)} | validated {validated_count} | "
            + (
                "generated " + ",".join(str(i + 1) for i in generated)
                if generated else "disk only"
            )
        )
        if interrupted:
            status += f" | INTERRUPTED after clip {int(interrupted_after)} | checkpoint saved"
        cache_mb = _cache_size_mb(data_path, manifest_path)
        final_cache_resolution = _resolution_from_manifest(final_manifest)

        _send_extender_progress(owner, -1, len(clips), "idle", status)
        ui_state = {
            "generation_mode": "fl2va",
            "clips_json": normalized_json,
            "clip_count": len(clips),
            "cached_count": cached_count,
            "validated_count": validated_count,
            "cached_clip_ids": sorted(cached_ids),
            "validated_clip_ids": sorted(validated_ids),
            "computed_clip_ids": sorted(computed_clip_ids),
            "computed_indices": [],
            "checkpoint_active": bool(interrupted),
            "checkpoint_interrupted": bool(interrupted),
            "checkpoint_snapshot_count": int(interrupted_after if interrupted else 0),
            "continuity_signatures": continuity_signatures,
            "generated": [i + 1 for i in generated],
            "status": status,
            "resolved_width": resolved_width,
            "resolved_height": resolved_height,
            "resolution_mode": str(resolution.get("mode") or "manual"),
            "resolution_guide": (
                "clip_0" if resolution.get("mode") == "source_video"
                else ("fl_keyframe" if frame_guides else "")
            ),
            "resolution_fallback": bool(resolution.get("fallback", False)),
            "megapixels": float(resolution.get("megapixels", megapixels)),
            "cache_width": int(final_cache_resolution["width"]) if final_cache_resolution else 0,
            "cache_height": int(final_cache_resolution["height"]) if final_cache_resolution else 0,
            "resolution_cache_reset": bool(resolution.get("cache_reset", False)),
            "continue_existing_video": dict(continue_existing_video) if continue_existing_video is not None else None,
            "source_video_normalized": dict(source_meta) if source_meta is not None else None,
            "continue_video_resize": dict(continue_video_resize) if continue_existing_video is not None else None,
            "reference_count": 0,
            "reference_video_count": 0,
            "reference_video_audio_count": 0,
            "reference_audio_count": 0,
            "prompt_pack_connected": external_prompt_pack is not None,
            "prompt_pack_imported": bool(prompt_pack_imported),
            "prompt_pack_count": int(len(external_prompt_pack.get("prompts") or [])) if external_prompt_pack is not None else 0,
            "prompt_pack_signature": str(active_prompt_pack_signature or ""),
            "per_clip_lora_count": int(sum(len(cfg.get("loras") or []) for cfg in clips)),
            "build": BUILD,
        }
        return {
            "ui": {"h3_extender_state": [ui_state]},
            "result": (
                previous_handle,
                int(len(clips)),
                int(validated_count),
                status,
                float(cache_mb),
                BUILD,
            ),
        }

    @_carry_face_refine_runtime
    @_capture_full_batch_project
    def extend(
        self,
        model,
        clip,
        vae,
        run_mode,
        width,
        height,
        ref_image_size,
        steps,
        sampler_name,
        scheduler,
        denoise,
        context_length,
        audio_context_length,
        clips_json,
        resolution_mode="auto_from_ref",
        megapixels=DEFAULT_MEGAPIXELS,
        refs_json=None,
        generation_mode="ref2va",
        motion_context=True,
        refine_enabled=False,
        refine_scale=1.5,
        refine_steps=4,
        refine_denoise=0.30,
        prompt_pack=None,
        ref_pack=None,
        unique_id=None,
        prompt=None,
        **kwargs,
    ):
        generation_mode = _normalize_generation_mode(generation_mode)
        motion_context = bool(motion_context)
        refine_enabled = bool(refine_enabled)
        refine_scale = max(1.0, min(2.0, float(refine_scale)))
        refine_steps = max(1, int(refine_steps))
        refine_denoise = max(0.01, min(1.0, float(refine_denoise)))
        external_sigmas = kwargs.get("sigmas")
        sample_sigmas = _resolve_sample_sigmas(external_sigmas, denoise)
        continue_video_input = kwargs.get("continue_existing_video")
        continue_existing_video = (
            _continue_video_from_native_input(continue_video_input)
            if continue_video_input is not None
            else _continue_video_from_state(clips_json)
        )
        continue_video_resize = _continue_resize_from_state(clips_json)
        if refine_enabled and continue_existing_video is not None:
            raise ValueError(
                "MiniMax H3 Extender 3.0: Latent Refine is not yet available with Clip 0 / continue_existing_video, "
                "because Clip 0 must share the refined output resolution for final concatenation."
            )
        stored_prompt_pack_signature = _prompt_pack_signature_from_state(clips_json)
        clips = _parse_clips_json(clips_json, generation_mode, motion_context)
        external_prompt_pack = _normalize_external_prompt_pack(prompt_pack)
        clips, active_prompt_pack_signature, prompt_pack_imported, _prompt_pack_count_changed = (
            _sync_clips_from_prompt_pack(
                clips,
                external_prompt_pack,
                stored_prompt_pack_signature,
            )
        )
        owner = str(unique_id if unique_id is not None else "h3_extender")
        if external_prompt_pack is None:
            active_prompt_pack_signature = ""

        requested_export_profile = _final_decode_profile_from_prompt(prompt, owner)

        if generation_mode == "fl2va":
            return self._extend_fl2va(
                owner=owner,
                clips=clips,
                active_prompt_pack_signature=active_prompt_pack_signature,
                prompt_pack_imported=prompt_pack_imported,
                external_prompt_pack=external_prompt_pack,
                model=model,
                fl2va_model=kwargs.get("fl2va_model"),
                clip=clip,
                vae=vae,
                audio_vae=kwargs.get("audio_vae"),
                run_mode=run_mode,
                width=width,
                height=height,
                steps=steps,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=denoise,
                resolution_mode=resolution_mode,
                megapixels=megapixels,
                export_profile=requested_export_profile,
                context_length=context_length,
                audio_context_length=audio_context_length,
                continue_existing_video=continue_existing_video,
                continue_video_resize=continue_video_resize,
                sigmas=external_sigmas,
                refine_enabled=refine_enabled, refine_scale=refine_scale,
                refine_steps=refine_steps, refine_denoise=refine_denoise,
            )

        if not motion_context:
            return _run_ref2va_independent(
                self, owner=owner, clips=clips,
                active_prompt_pack_signature=active_prompt_pack_signature,
                prompt_pack_imported=prompt_pack_imported,
                external_prompt_pack=external_prompt_pack,
                model=model, clip=clip, vae=vae, audio_vae=kwargs.get("audio_vae"),
                run_mode=run_mode, width=width, height=height,
                ref_image_size=ref_image_size, steps=steps,
                sampler_name=sampler_name, scheduler=scheduler, denoise=denoise,
                resolution_mode=resolution_mode, megapixels=megapixels,
                refs_json=refs_json, ref_pack=ref_pack,
                export_profile=requested_export_profile, kwargs=kwargs,
                context_length=context_length,
                audio_context_length=audio_context_length,
                continue_existing_video=continue_existing_video,
                continue_video_resize=continue_video_resize,
                sigmas=external_sigmas,
                refine_enabled=refine_enabled, refine_scale=refine_scale,
                refine_steps=refine_steps, refine_denoise=refine_denoise,
            )

        data_path, manifest_path, manifest = _manifest_for_extender(owner, FPS)

        # If cards were removed, trim the physical cache immediately.
        if len(manifest.get("segments", [])) > len(clips):
            manifest = _truncate_chain(
                data_path, manifest_path, manifest, len(clips)
            )

        segments = manifest.get("segments", [])

        # Optional Clip 0: a real existing video that anchors the project. The
        # source file itself remains immutable in the content-addressed media
        # store; the causal chain owns one 24-fps normalized disk working copy.
        # Changing/removing Clip 0 necessarily invalidates the generated chain,
        # because clip 1's Motion Context changes at its root.
        source_meta = None
        previous_source = manifest.get("source_video") if isinstance(manifest.get("source_video"), dict) else None
        wanted_source_id = str(continue_existing_video.get("id") or "") if continue_existing_video is not None else ""
        previous_source_id = str(previous_source.get("id") or "") if previous_source is not None else ""
        target_width = target_height = 0
        target_resize_mode = "original"
        if continue_existing_video is not None:
            target_width, target_height, target_resize_mode = _continue_target_resolution(
                continue_existing_video,
                continue_video_resize,
            )
        source_changed = wanted_source_id != previous_source_id
        working_geometry_changed = bool(
            continue_existing_video is not None
            and previous_source is not None
            and (
                int(previous_source.get("width", 0) or 0) != int(target_width)
                or int(previous_source.get("height", 0) or 0) != int(target_height)
            )
        )
        source_working_changed = source_changed or working_geometry_changed

        if source_working_changed:
            if segments:
                manifest = _truncate_chain(data_path, manifest_path, manifest, 0)
                segments = []
            _clear_continue_source_derivatives(data_path, remove_working=True)
            manifest = dict(manifest)
            manifest.pop("source_video", None)
            manifest["updated_at"] = time.time()
            _write_json_atomic(manifest_path, manifest)

        if continue_existing_video is not None:
            working_source = _continue_source_working_path(data_path)
            if (
                not source_working_changed
                and previous_source is not None
                and working_source.exists()
                and str(previous_source.get("id") or "") == wanted_source_id
            ):
                source_meta = dict(previous_source)
                source_meta["resize_mode"] = str(target_resize_mode)
                source_meta["source_width"] = int(continue_existing_video.get("width", 0) or source_meta.get("source_width", 0) or 0)
                source_meta["source_height"] = int(continue_existing_video.get("height", 0) or source_meta.get("source_height", 0) or 0)
                _validate_continue_source_geometry(source_meta)
            else:
                _send_extender_progress(
                    owner,
                    -1,
                    len(clips),
                    "preparing",
                    f"Preparing Clip 0 {target_width}x{target_height} @ {FPS} fps",
                )
                source_meta = _normalize_continue_source(
                    data_path,
                    continue_existing_video,
                    target_width,
                    target_height,
                    target_resize_mode,
                )
            manifest = dict(manifest)
            manifest["source_video"] = dict(source_meta)
            manifest["updated_at"] = time.time()
            _write_json_atomic(manifest_path, manifest)

        # Never silently turn a user-validated clip back into an active clip.
        # The loop below enforces the hard invariant: Validated=True can only be
        # reused from disk; if its cache is missing we stop with an explicit
        # error instead of falling through to the sampler.

        refs = _parse_refs_json(refs_json)
        external_ref_pack = _normalize_external_ref_pack(ref_pack)
        local_picture_slots = _local_picture_slot_reservations(clips)
        refs, ref_pack_imported_slots, ref_pack_skipped_slots = _sync_refs_from_ref_pack(
            refs,
            external_ref_pack,
            local_picture_slots,
        )
        if (ref_pack_imported_slots or ref_pack_skipped_slots) and external_ref_pack is not None:
            _send_extender_ref_pack_import(
                owner,
                _refs_json(refs),
                ref_pack_imported_slots,
                int(external_ref_pack.get("count", 0) or 0),
                external_ref_pack.get("source") or "External reference pack",
                skipped_slots=ref_pack_skipped_slots,
            )
        refs_signature = _refs_signature(refs)
        if source_meta is not None:
            working_width, working_height = _validate_continue_source_geometry(source_meta)
            requested_resolution = {
                "width": int(working_width),
                "height": int(working_height),
                "mode": "source_video",
                "source_resize_mode": str(target_resize_mode),
                "guide_ref": None,
                "guide_src_width": int(continue_existing_video.get("width", 0) or 0),
                "guide_src_height": int(continue_existing_video.get("height", 0) or 0),
                "fallback": False,
                "megapixels": float(working_width * working_height) / 1_000_000.0,
            }
        else:
            requested_resolution = _resolve_generation_resolution(
                resolution_mode,
                megapixels,
                width,
                height,
                refs,
            )

        cache_resolution = _resolution_from_manifest(manifest)
        cache_has_segments = bool(segments) and cache_resolution is not None

        # Resolution is a live generation setting again. Auto/MP or Manual
        # width/height may be changed at any time, exactly like the old external
        # Scale Image -> Get Image Size workflow. A latent chain cannot mix two
        # geometries, so when the requested size changes we restart only the
        # generated cache while preserving every card/prompt/seed/config.
        #
        # A .ext Load is handled in the frontend by putting the exact archived
        # cache width/height into Manual mode. Therefore the imported project
        # continues at its stored geometry until the user explicitly changes the
        # resolution controls afterwards.
        resolution = dict(requested_resolution)
        resolution["requested_width"] = int(requested_resolution["width"])
        resolution["requested_height"] = int(requested_resolution["height"])
        resolution["cache_reset"] = False

        resolved_width = int(resolution["width"])
        resolved_height = int(resolution["height"])
        expected_cache_width, expected_cache_height = (
            target_dimensions(resolved_width, resolved_height, refine_scale)
            if refine_enabled else (resolved_width, resolved_height)
        )
        refine_payload = _refine_settings_payload(
            refine_enabled, refine_scale, refine_steps, refine_denoise, external_sigmas
        )
        refine_mode_changed = bool(
            cache_has_segments and _refine_settings_changed(manifest, refine_payload)
        )

        requested_mismatch = bool(
            cache_has_segments
            and (
                int(cache_resolution["width"]) != int(expected_cache_width)
                or int(cache_resolution["height"]) != int(expected_cache_height)
                or refine_mode_changed
            )
        )
        previous_cache_resolution = dict(cache_resolution) if requested_mismatch else None

        if requested_mismatch:
            # Resolution is the one unavoidable global invalidation: latent
            # geometry cannot be mixed inside one sequential disk chain.
            manifest = _truncate_chain(data_path, manifest_path, manifest, 0)
            segments = []
            cache_resolution = None
            cache_has_segments = False
            resolution["cache_reset"] = True
            for cfg in clips:
                cfg["validated"] = False
            try:
                preview_path = _decoded_preview_cache_path(data_path)
                if preview_path.exists():
                    preview_path.unlink()
            except Exception:
                pass

        if prompt_pack_imported and external_prompt_pack is not None:
            imported_json = _state_json(
                clips, active_prompt_pack_signature, "ref2va", motion_context=True,
                continue_existing_video=continue_existing_video,
                continue_video_resize=(continue_video_resize if continue_existing_video is not None else None),
            )
            _send_extender_prompt_pack_import(
                owner,
                imported_json,
                len(external_prompt_pack.get("prompts") or []),
                external_prompt_pack.get("source") or "External prompt pack",
            )

        # References are intentionally user-controlled. The Extender never
        # associates a Ref number with a clip number and never decides which clip
        # becomes obsolete after a reference edit. Keep this fingerprint as
        # informational project/cache metadata, never as an invalidation key.
        manifest = _load_manifest_from_paths(data_path, manifest_path) or manifest
        manifest = dict(manifest)
        manifest["extender_refs_signature"] = refs_signature
        manifest["extender_ref_ids"] = [
            ref.get("id") if isinstance(ref, dict) else None for ref in refs
        ]
        manifest["refine_mode"] = dict(refine_payload)
        manifest["base_resolution"] = {"width": resolved_width, "height": resolved_height}
        manifest["updated_at"] = time.time()
        _write_json_atomic(manifest_path, manifest)

        manifest, active_export_profile = _pin_full_batch_export_profile(
            manifest_path, manifest, run_mode, requested_export_profile
        )
        clear_full_batch_interrupt(owner, "ref2va")
        manifest, _resume_checkpoint = _begin_batch_checkpoint(
            manifest_path, manifest, run_mode
        )

        resolution_mismatch = False

        audio_vae = kwargs.get("audio_vae")
        legacy_ref_audio = kwargs.get("ref_audio")
        ref_audios = [kwargs.get(f"ref_audio_{index}") for index in range(1, MAX_STANDALONE_AUDIO_REFS + 1)]
        if all(audio is None for audio in ref_audios) and legacy_ref_audio is not None:
            ref_audios[0] = legacy_ref_audio
        ref_videos = [kwargs.get(f"ref_video_{index}") for index in range(1, MAX_VIDEO_REFS + 1)]
        ref_video_fps = [kwargs.get(f"ref_video_fps_{index}", float(FPS)) for index in range(1, MAX_VIDEO_REFS + 1)]
        ref_video_audios = [kwargs.get(f"ref_video_audio_{index}") for index in range(1, MAX_VIDEO_REFS + 1)]
        active_ref_video_count = sum(video is not None for video in ref_videos)
        active_ref_video_audio_count = sum(audio is not None for audio in ref_video_audios)
        active_ref_audio_count = sum(audio is not None for audio in ref_audios)
        # Keep independent logical audio timelines, including cached/validated
        # cards. This is the Motion Context ON path: each continuation includes
        # a context prefix that is trimmed at assembly, so its timeline reference
        # must include the same nominal overlap. The Motion Context OFF path
        # uses the default zero overlap in ref2va_independent.py.
        standalone_audio_clip_plan = _build_standalone_audio_clip_plan(
            clips, ref_audios, overlap_frames=int(context_length),
        )
        standalone_audio_cache = {}
        local_media_decode_cache = {}

        ref_items = None
        ref_blocks = None
        active_picture_slots = None
        active_video_slots = None
        prepared_ref_frame_count = None
        # Keep image VAE blocks once (duration-independent) and at most two
        # duration-specific video/audio latent block sets. Returning to a recent
        # duration therefore avoids expensive VAE re-encoding without retaining
        # the much larger Qwen RGB presentation frames for every duration.
        prepared_image_blocks = None
        prepared_video_blocks_by_frame_count = {}

        disk_join = MiniMaxH3MotionContextDiskJoin()
        motion = MiniMaxH3MotionContextRAM()

        previous_handle = None
        previous_proxy = None
        generated = []
        statuses = []
        interrupted = False
        interrupted_after = 0

        if str(run_mode) == "full_batch":
            _LOG.info(
                "H3 Full Batch Ref2VA start: validated=%s cached_segments=%d",
                [bool(c.get("validated", False)) for c in clips],
                len((_load_manifest_from_paths(data_path, manifest_path) or {}).get("segments", [])),
            )

        # Walk the card list in order. Cached TRUE clips are metadata-only;
        # active clips sample and are written immediately to disk.
        for i, cfg in enumerate(clips):
            if (
                str(run_mode) == "full_batch"
                and i > 0
                and full_batch_interrupt_requested(owner, "ref2va", consume=True)
            ):
                interrupted = True
                interrupted_after = i
                break

            # Refresh manifest state every iteration because Disk Join can
            # truncate or append the physical chain.
            current_manifest = _load_manifest_from_paths(data_path, manifest_path)
            existing_count = len(current_manifest.get("segments", [])) if current_manifest else 0
            existing = i < existing_count
            current_desc = (
                dict(current_manifest.get("segments", [])[i])
                if current_manifest is not None and existing
                else None
            )

            if bool(cfg.get("validated", False)):
                if not existing or current_desc is None:
                    raise RuntimeError(
                        f"MiniMax H3 Extender: Ref2VA clip {i + 1} is marked Validated "
                        "but its disk cache is missing. Refusing to rerender a validated clip. "
                        "Uncheck Validated explicitly if you want this clip rendered again."
                    )
                _LOG.info(
                    "H3 validated hard-skip: Ref2VA clip %d exists on disk; sampler forbidden",
                    i + 1,
                )
                result = disk_join.join(
                    samples=None,
                    trim_frames=None,
                    validated=True,
                    run_mode=str(run_mode),
                    fps=float(FPS),
                    previous_cache=previous_handle,
                    unique_id=f"extender_{owner}",
                )
                previous_handle = result[0]
                previous_proxy = result[1]
                statuses.append(result[4])
                continue

            if (
                str(run_mode) == "full_batch"
                and existing
                and current_desc is not None
                and bool(current_desc.get("computed", False))
                and not bool(current_desc.get("validated", False))
            ):
                _LOG.info(
                    "H3 COMPUTED hard-reuse: Ref2VA clip %d exists on disk; sampler forbidden",
                    i + 1,
                )
                result = disk_join.join(
                    samples=None,
                    trim_frames=None,
                    validated=False,
                    run_mode=str(run_mode),
                    fps=float(FPS),
                    previous_cache=previous_handle,
                    unique_id=f"extender_{owner}",
                    reuse_existing=True,
                )
                previous_handle = result[0]
                previous_proxy = result[1]
                statuses.append(result[4])
                _send_extender_progress(
                    owner, i, len(clips), "sampling",
                    f"Checking Ref2VA checkpoint {i + 1}/{len(clips)}",
                )
                cache_full_batch_ref2va_segment(
                    data_path, manifest_path, i, vae, audio_vae, float(FPS),
                    export_profile=active_export_profile,
                    color_adjustment=cfg.get("color_adjustment"),
                )
                _cleanup_full_batch_aimdo_between_clips("Ref2VA Motion ON", i)
                continue

            # Reaching this point with Validated=True is a programming error.
            # Never recover by sampling: validated clips are immutable until the
            # user explicitly unchecks them.
            if bool(cfg.get("validated", False)):
                raise RuntimeError(
                    f"MiniMax H3 Extender invariant: Ref2VA clip {i + 1} reached the sampler path while Validated."
                )

            # Any active clip is unvalidated. Make sure everything after it is
            # false in the serialized state as well.
            _send_extender_progress(
                owner,
                i,
                len(clips),
                "preparing",
                f"Preparing clip {i + 1}/{len(clips)}",
            )
            cfg["validated"] = False
            for j in range(i + 1, len(clips)):
                clips[j]["validated"] = False

            frame_count = _duration_to_frames(cfg["duration"])

            # Global references keep their historical semantics. Local references
            # are clip-only additions that occupy still-free logical Picture/Video/Audio
            # slots; they never replace/remap a global slot silently.
            local_refs = _normalize_local_refs(cfg.get("local_refs"))
            clip_refs = list(refs)
            clip_ref_videos = list(ref_videos)
            clip_ref_video_fps = list(ref_video_fps)
            clip_ref_video_audios = list(ref_video_audios)

            local_visual = False
            for item in local_refs.get("images", []):
                slot = int(item["slot"])
                if clip_refs[slot - 1] is not None:
                    _LOG.warning(
                        "H3 Extender: Clip %d local Picture %d overrides a conflicting global Picture %d for this clip.",
                        i + 1,
                        slot,
                        slot,
                    )
                clip_refs[slot - 1] = item["ref"]
                local_visual = True

            for item in local_refs.get("videos", []):
                slot = int(item["slot"])
                if clip_ref_videos[slot - 1] is not None:
                    _LOG.warning(
                        "H3 Extender: Clip %d local Video %d overrides a conflicting global Video %d for this clip.",
                        i + 1,
                        slot,
                        slot,
                    )
                clip_ref_videos[slot - 1] = _load_local_video_media(
                    item["media"], frame_count, cache=local_media_decode_cache
                )
                clip_ref_video_fps[slot - 1] = float(FPS)
                clip_ref_video_audios[slot - 1] = None
                local_visual = True

            # Standalone global Audio selection remains exactly as before. Local
            # Audio refs are explicit per-card additions and therefore always used
            # by that card, at source offset zero.
            selected_ref_audios, selected_audio_slots, selected_audio_offsets = standalone_audio_clip_plan[i]
            selected_ref_audios = list(selected_ref_audios)
            selected_audio_slots = list(selected_audio_slots)
            selected_audio_offsets = dict(selected_audio_offsets)
            local_audio_slots = set()
            for item in local_refs.get("audios", []):
                slot = int(item["slot"])
                if ref_audios[slot - 1] is not None:
                    _LOG.warning(
                        "H3 Extender: Clip %d local Audio %d overrides a conflicting global Audio %d for this clip.",
                        i + 1,
                        slot,
                        slot,
                    )
                selected_ref_audios[slot - 1] = _load_local_audio_media(
                    item["media"], cache=local_media_decode_cache
                )
                if slot not in selected_audio_slots:
                    selected_audio_slots.append(slot)
                selected_audio_offsets[slot] = 0.0
                local_audio_slots.add(slot)
            selected_audio_slots = sorted(set(int(x) for x in selected_audio_slots))
            selected_ref_audio_count = len(selected_audio_slots)

            active_clip_video_count = sum(video is not None for video in clip_ref_videos)
            clip_mixed_ref_count = (
                _reference_count(clip_refs)
                + active_clip_video_count
                + selected_ref_audio_count
            )
            if clip_mixed_ref_count > MAX_MIXED_REF_ITEMS:
                raise ValueError(
                    f"MiniMax H3 Extender: Clip {i + 1} has {clip_mixed_ref_count} mixed references; "
                    f"MiniMax H3 supports at most {MAX_MIXED_REF_ITEMS}."
                )

            if local_visual:
                # Beta path: only clips that own local image/video refs rebuild
                # visual conditioning. Clips without locals keep the optimized
                # global-reference cache unchanged.
                clip_base_items, clip_base_blocks, clip_picture_slots, clip_video_slots = _prepare_shared_refs(
                    vae,
                    audio_vae,
                    resolved_width,
                    resolved_height,
                    str(ref_image_size),
                    clip_refs,
                    ref_videos=clip_ref_videos,
                    ref_video_fps=clip_ref_video_fps,
                    ref_video_audios=clip_ref_video_audios,
                    standalone_audio_count=0,
                    frame_count=frame_count,
                )
            else:
                needs_ref_prepare = (
                    ref_items is None
                    or ref_blocks is None
                    or active_picture_slots is None
                    or active_video_slots is None
                    or (active_ref_video_count and prepared_ref_frame_count != frame_count)
                )
                if needs_ref_prepare:
                    cached_video_blocks = prepared_video_blocks_by_frame_count.get(int(frame_count))
                    ref_items, ref_blocks, active_picture_slots, active_video_slots = _prepare_shared_refs(
                        vae,
                        audio_vae,
                        resolved_width,
                        resolved_height,
                        str(ref_image_size),
                        refs,
                        ref_videos=ref_videos,
                        ref_video_fps=ref_video_fps,
                        ref_video_audios=ref_video_audios,
                        standalone_audio_count=0,
                        frame_count=frame_count,
                        cached_image_blocks=prepared_image_blocks,
                        cached_video_blocks=cached_video_blocks,
                    )
                    image_block_count = len(active_picture_slots or [])
                    if prepared_image_blocks is None:
                        prepared_image_blocks = list((ref_blocks or [])[:image_block_count])
                    if active_ref_video_count:
                        duration_key = int(frame_count)
                        prepared_video_blocks_by_frame_count.pop(duration_key, None)
                        prepared_video_blocks_by_frame_count[duration_key] = list((ref_blocks or [])[image_block_count:])
                        while len(prepared_video_blocks_by_frame_count) > 2:
                            oldest_key = next(iter(prepared_video_blocks_by_frame_count))
                            prepared_video_blocks_by_frame_count.pop(oldest_key, None)
                    prepared_ref_frame_count = frame_count
                clip_base_items = ref_items or []
                clip_base_blocks = ref_blocks or []
                clip_picture_slots = active_picture_slots or []
                clip_video_slots = active_video_slots or []

            clip_ref_items = list(clip_base_items or [])
            clip_ref_blocks = list(clip_base_blocks or [])
            audio_native_offset = sum(
                1
                for item in (clip_base_items or [])
                if isinstance(item, dict) and item.get("type") == "audio"
            )
            if selected_ref_audio_count:
                if (_reference_count(clip_refs) + active_clip_video_count) < 1:
                    raise ValueError(
                        "MiniMax H3 Extender: standalone reference audio requires at least one image or video reference."
                    )
                audio_items, audio_blocks, selected_audio_slots = _prepare_standalone_audio_refs(
                    audio_vae,
                    selected_ref_audios,
                    selected_audio_offsets,
                    frame_count / float(FPS),
                    cache=standalone_audio_cache,
                    full_audio_slots=local_audio_slots,
                    log_timeline=True,
                )
                clip_ref_items.extend(audio_items)
                clip_ref_blocks.extend(audio_blocks)

            clip_model, clip_text_encoder = _apply_per_clip_loras(
                self, model, clip, cfg.get("loras"), i
            )

            positive, latent = _make_ref2va_conditioning(
                clip_text_encoder,
                vae,
                cfg["prompt"],
                resolved_width,
                resolved_height,
                frame_count,
                clip_ref_items,
                clip_ref_blocks,
                clip_picture_slots,
                clip_video_slots,
                active_audio_slots=selected_audio_slots,
                audio_native_offset=audio_native_offset,
            )

            trim_frames = None
            first_visible_offset = 0
            if i > 0:
                if previous_proxy is None:
                    raise RuntimeError(
                        "MiniMax H3 Extender: previous cached latent is unavailable."
                    )
                base_context_proxy = (
                    _resize_context_latent_spatial(previous_proxy, resolved_width, resolved_height)
                    if refine_enabled else previous_proxy
                )
                positive, trim_frames, _, _, _ = motion.apply(
                    positive,
                    latent,
                    base_context_proxy,
                    str(context_length),
                    int(audio_context_length),
                )
                if base_context_proxy is not previous_proxy:
                    del base_context_proxy
            elif source_meta is not None:
                _send_extender_progress(
                    owner, i, len(clips), "preparing", "Encoding Clip 0 head guide",
                )
                source_context, source_guide_latent = _build_continue_context_latent(
                    vae,
                    audio_vae,
                    data_path,
                    source_meta,
                    int(context_length),
                    int(audio_context_length),
                )
                base_positive = positive
                motion_positive, source_trim, _, audio_tokens, _ = motion.apply(
                    positive,
                    latent,
                    source_context,
                    str(context_length),
                    int(audio_context_length),
                )
                positive = _continue_head_guide_conditioning(
                    base_positive,
                    motion_positive,
                    source_guide_latent,
                )
                first_visible_offset = int(source_trim)
                _LOG.info(
                    "MiniMax H3 Extender: Clip 0 -> Clip 1 uses one %d-frame "
                    "head guide at frame 0; preserved %d audio latent steps; trim=%d",
                    int(source_trim), int(audio_tokens), int(source_trim),
                )
                del source_context, source_guide_latent, motion_positive, base_positive

            _send_extender_progress(
                owner,
                i,
                len(clips),
                "sampling",
                f"Rendering clip {i + 1}/{len(clips)}",
            )

            sampled = _sample_h3(
                clip_model,
                positive,
                latent,
                cfg["seed"],
                str(sampler_name),
                str(scheduler),
                int(steps),
                float(denoise),
                sigmas=sample_sigmas,
            )
            if refine_enabled:
                first_pass = sampled
                sampled, refine_trim, _refine_w, _refine_h = _refine_ref2va_sample(
                    owner=owner, clip_index=i, clip_count=len(clips), sampled=first_pass,
                    clip_model=clip_model, clip_text_encoder=clip_text_encoder, vae=vae,
                    prompt=cfg["prompt"], frame_count=frame_count,
                    clip_ref_items=clip_ref_items, clip_ref_blocks=clip_ref_blocks,
                    clip_picture_slots=clip_picture_slots, clip_video_slots=clip_video_slots,
                    selected_audio_slots=selected_audio_slots, audio_native_offset=audio_native_offset,
                    seed=cfg["seed"], sampler_name=str(sampler_name), scheduler=str(scheduler),
                    refine_scale=refine_scale, refine_steps=refine_steps, refine_denoise=refine_denoise,
                    external_sigmas=external_sigmas, motion=motion,
                    previous_refined_proxy=(previous_proxy if i > 0 else None),
                    context_length=context_length, audio_context_length=audio_context_length,
                )
                del first_pass
                if refine_trim is not None:
                    trim_frames = refine_trim

            result = disk_join.join(
                samples=sampled,
                trim_frames=trim_frames,
                validated=False,
                run_mode=str(run_mode),
                fps=float(FPS),
                previous_cache=previous_handle,
                unique_id=f"extender_{owner}",
                generation_clip_id=cfg["id"],
                computed=(str(run_mode) == "full_batch"),
                generation_seed=cfg["seed"],
                first_visible_offset=int(first_visible_offset),
            )
            previous_handle = result[0]
            previous_proxy = result[1]
            statuses.append(result[4])
            generated.append(i)

            # The sampled latent is safely on disk. Release generation tensors
            # before VideoVAE is staged, then create the same decoded segment
            # cache used by Clip-by-Clip. This turns every completed Full-Batch
            # clip into a real resumable checkpoint rather than postponing one
            # giant decode pass until the end.
            del sampled, positive, latent, clip_model, clip_text_encoder

            if str(run_mode) == "full_batch":
                _send_extender_progress(
                    owner, i, len(clips), "sampling",
                    f"Caching Ref2VA clip {i + 1}/{len(clips)}",
                )
                cache_full_batch_ref2va_segment(
                    data_path, manifest_path, i, vae, audio_vae, float(FPS),
                    export_profile=active_export_profile,
                    color_adjustment=cfg.get("color_adjustment"),
                )
                _cleanup_full_batch_aimdo_between_clips("Ref2VA Motion ON", i)

            _send_extender_progress(
                owner,
                i,
                len(clips),
                "complete",
                f"Clip {i + 1}/{len(clips)} complete",
            )

            if (
                str(run_mode) == "full_batch"
                and full_batch_interrupt_requested(owner, "ref2va", consume=True)
            ):
                interrupted = True
                interrupted_after = i + 1
                break

            if str(run_mode) == "clip_by_clip":
                break

        # A clip_by_clip run may stop before walking all cards; the last handle
        # is still exactly the active cached prefix expected by Final Decode.
        if previous_handle is None:
            # This can only happen if the workflow contains no valid cards,
            # which _parse_clips_json prevents. Keep a defensive error anyway.
            raise RuntimeError("MiniMax H3 Extender: sequence produced no cache handle.")

        # Final Decode must know the FULL configured timeline in Clip-by-Clip.
        previous_handle = dict(previous_handle)
        previous_handle["project_total_clips"] = int(len(clips))
        final_manifest = _load_manifest_from_paths(data_path, manifest_path)
        if str(run_mode) == "full_batch" and final_manifest is not None:
            if interrupted:
                final_manifest = _interrupt_batch_checkpoint(
                    manifest_path,
                    final_manifest,
                    interrupted_after,
                    len(clips),
                )
                previous_handle = dict(previous_handle)
                previous_handle["interrupted"] = True
                previous_handle["snapshot_count"] = int(interrupted_after)
                previous_handle["project_total_clips"] = int(len(clips))
                previous_handle["status"] = f"interrupted after clip {int(interrupted_after)}"
            else:
                final_manifest = _finish_batch_checkpoint(manifest_path, final_manifest)

        # Persist the causal clip-id order as metadata only. This does not alter
        # Motion Context execution; it lets the frontend detect a timeline edit
        # made while independent Ref2VA was active and avoid restoring an old
        # positional validation onto a newly inserted card.
        if final_manifest is not None:
            causal_cached_count = len(final_manifest.get("segments", []))
            wanted_lineage = [str(cfg.get("id") or f"clip_{idx + 1}") for idx, cfg in enumerate(clips[:causal_cached_count])]
            if list(final_manifest.get("extender_clip_ids") or []) != wanted_lineage:
                final_manifest = dict(final_manifest)
                final_manifest["extender_clip_ids"] = wanted_lineage
                final_manifest["updated_at"] = time.time()
                _write_json_atomic(manifest_path, final_manifest)

        # Color grading is montage metadata only. Keep it attached to each cached
        # decoded segment without invalidating latents or validation state.
        if final_manifest is not None:
            color_segments = [dict(x) for x in final_manifest.get("segments", [])]
            color_changed = False
            for color_i, desc in enumerate(color_segments):
                if color_i >= len(clips):
                    break
                wanted = _normalize_color_adjustment(clips[color_i].get("color_adjustment"))
                if desc.get("color_adjustment") != wanted:
                    desc["color_adjustment"] = wanted
                    desc["final_video_dirty"] = True
                    color_segments[color_i] = desc
                    color_changed = True
            if color_changed:
                final_manifest = dict(final_manifest)
                final_manifest["segments"] = color_segments
                final_manifest["updated_at"] = time.time()
                _write_json_atomic(manifest_path, final_manifest)

        final_cache_resolution = _resolution_from_manifest(final_manifest)
        cached_count = len(final_manifest.get("segments", []))
        validated_count = 0
        for desc in final_manifest.get("segments", []):
            if bool(desc.get("validated", False)):
                validated_count += 1
            else:
                break
        computed_indices = _ref2va_computed_indices(final_manifest)

        normalized_json = _state_json(
            clips, active_prompt_pack_signature, generation_mode, motion_context=True,
            continue_existing_video=continue_existing_video,
            continue_video_resize=(continue_video_resize if continue_existing_video is not None else None),
        )
        if resolution.get("mode") == "source_video":
            resize_label = str(resolution.get("source_resize_mode") or target_resize_mode or "original")
            resolution_text = f"{resolved_width}x{resolved_height} from Clip 0 ({resize_label} resize)"
        elif resolution.get("mode") == "auto_from_ref" and resolution.get("guide_ref") is not None:
            resolution_text = (
                f"{resolved_width}x{resolved_height} from ref_{int(resolution['guide_ref'])} "
                f"@ {float(resolution['megapixels']):.2f}MP"
            )
        elif resolution.get("fallback"):
            resolution_text = f"{resolved_width}x{resolved_height} manual fallback (no image ref)"
        else:
            resolution_text = f"{resolved_width}x{resolved_height} manual"

        if resolution.get("cache_reset") and previous_cache_resolution:
            resolution_text += (
                f" | resolution changed from "
                f"{int(previous_cache_resolution['width'])}x{int(previous_cache_resolution['height'])}: cache restarted"
            )
        prompt_pack_text = ""
        if external_prompt_pack is not None:
            prompt_pack_text = (
                f" | prompt pack {len(external_prompt_pack.get('prompts') or [])}"
                + (" imported" if prompt_pack_imported else " linked")
            )
        ref_pack_text = ""
        if external_ref_pack is not None:
            connected_ref_count = int(external_ref_pack.get("count", 0) or 0)
            details = []
            if ref_pack_imported_slots:
                imported_text = ",".join(str(i) for i in ref_pack_imported_slots)
                details.append(f"imported Ref {imported_text}")
            if ref_pack_skipped_slots:
                skipped_text = ",".join(str(i) for i in ref_pack_skipped_slots)
                details.append(f"ignored local-reserved Ref {skipped_text}")
            ref_pack_text = f" | ref pack {connected_ref_count} linked"
            if details:
                ref_pack_text += ", " + "; ".join(details)
        status = (
            f"{str(run_mode)} | {resolution_text} | refs {_reference_count(refs)} | video refs {active_ref_video_count}"
            f" | video audios {active_ref_video_audio_count} | audio refs {active_ref_audio_count} | cached {cached_count}/{len(clips)} | "
            f"validated {validated_count}{prompt_pack_text}{ref_pack_text} | "
            + (
                "generated " + ",".join(str(i + 1) for i in generated)
                if generated
                else "disk only"
            )
        )
        if interrupted:
            status += f" | INTERRUPTED after clip {int(interrupted_after)} | checkpoint saved"
        cache_mb = _cache_size_mb(data_path, manifest_path)

        _send_extender_progress(
            owner,
            -1,
            len(clips),
            "idle",
            status,
        )

        ui_state = {
            "generation_mode": "ref2va",
            "clips_json": normalized_json,
            "clip_count": len(clips),
            "cached_count": cached_count,
            "validated_count": validated_count,
            "cached_clip_ids": [str(x) for x in list((final_manifest or {}).get("extender_clip_ids") or [])[:cached_count] if str(x)],
            "validated_clip_ids": [str(x) for x in list((final_manifest or {}).get("extender_clip_ids") or [])[:validated_count] if str(x)],
            "computed_indices": computed_indices,
            "computed_clip_ids": [],
            "checkpoint_active": bool(interrupted),
            "checkpoint_interrupted": bool(interrupted),
            "checkpoint_snapshot_count": int(interrupted_after if interrupted else 0),
            "generated": [i + 1 for i in generated],
            "status": status,
            "resolved_width": resolved_width,
            "resolved_height": resolved_height,
            "resolution_mode": str(resolution.get("mode") or "manual"),
            "resolution_guide": (
                "clip_0"
                if resolution.get("mode") == "source_video"
                else (
                    f"ref_{int(resolution['guide_ref'])}"
                    if resolution.get("guide_ref") is not None
                    else ""
                )
            ),
            "resolution_guide_width": int(resolution.get("guide_src_width", 0) or 0),
            "resolution_guide_height": int(resolution.get("guide_src_height", 0) or 0),
            "resolution_fallback": bool(resolution.get("fallback", False)),
            "megapixels": float(resolution.get("megapixels", megapixels)),
            "cache_width": int(final_cache_resolution["width"]) if final_cache_resolution else 0,
            "cache_height": int(final_cache_resolution["height"]) if final_cache_resolution else 0,
            "resolution_mismatch": False,
            "resolution_cache_locked": False,
            "resolution_cache_reset": bool(resolution.get("cache_reset", False)),
            "continue_existing_video": dict(continue_existing_video) if continue_existing_video is not None else None,
            "source_video_normalized": dict(source_meta) if source_meta is not None else None,
            "continue_video_resize": dict(continue_video_resize) if continue_existing_video is not None else None,
            "reference_cache_reset": False,
            "reference_count": int(_reference_count(refs)),
            "reference_video_count": int(active_ref_video_count),
            "reference_video_audio_count": int(active_ref_video_audio_count),
            "reference_audio_count": int(active_ref_audio_count),
            "refs_json": _refs_json(refs),
            "requested_width": int(resolution.get("requested_width", resolved_width)),
            "requested_height": int(resolution.get("requested_height", resolved_height)),
            "prompt_pack_connected": external_prompt_pack is not None,
            "prompt_pack_imported": bool(prompt_pack_imported),
            "prompt_pack_count": int(len(external_prompt_pack.get("prompts") or [])) if external_prompt_pack is not None else 0,
            "prompt_pack_signature": str(active_prompt_pack_signature or ""),
            "ref_pack_connected": external_ref_pack is not None,
            "ref_pack_count": int(external_ref_pack.get("count", 0) or 0) if external_ref_pack is not None else 0,
            "ref_pack_imported_slots": [int(i) for i in ref_pack_imported_slots],
            "ref_pack_skipped_slots": [int(i) for i in ref_pack_skipped_slots],
            "per_clip_lora_count": int(sum(len(cfg.get("loras") or []) for cfg in clips)),
            "build": BUILD,
        }

        return {
            "ui": {"h3_extender_state": [ui_state]},
            "result": (
                previous_handle,
                int(len(clips)),
                int(validated_count),
                status,
                float(cache_mb),
                BUILD,
            ),
        }


def _continue_mode_cache_keys():
    return (("ref2va", True), ("ref2va", False), ("fl2va", False))


def _clear_continue_mode_caches(owner_id, *, preserve_for=None):
    """Clear every generated mode cache, optionally moving Clip 0 to a target.

    Mode changes with a connected Clip 0 deliberately invalidate all generated
    clips. The normalized source working copy is disk-only and can be moved
    atomically to the target mode cache so switching modes does not re-normalize
    the original video or keep duplicate full videos in RAM.
    """
    owner_id = str(owner_id)
    target_key = None
    if preserve_for is not None:
        target_mode, target_motion = preserve_for
        target_mode = _normalize_generation_mode(target_mode)
        target_key = (target_mode, bool(target_motion) if target_mode == "ref2va" else False)

    preserved_meta = None
    preserved_from = None
    preserved_temp = None
    if target_key is not None:
        for mode, motion in _continue_mode_cache_keys():
            cache_owner = _project_cache_owner_id(owner_id, mode, motion)
            data_path, manifest_path = _chain_paths(cache_owner)
            manifest = _load_manifest_from_paths(data_path, manifest_path)
            meta = (
                manifest.get("source_video")
                if isinstance(manifest, dict) and isinstance(manifest.get("source_video"), dict)
                else None
            )
            working = _continue_source_working_path(data_path)
            if meta is None or not working.exists() or working.stat().st_size <= 0:
                continue
            preserved_meta = dict(meta)
            preserved_from = working
            preserved_temp = _ensure_cache_root() / (
                f"_continue_mode_switch_{_safe_name(owner_id)}_{uuid.uuid4().hex}.mkv"
            )
            os.replace(working, preserved_temp)
            break

    try:
        for mode, motion in _continue_mode_cache_keys():
            cache_owner = _project_cache_owner_id(owner_id, mode, motion)
            data_path, _manifest_path = _chain_paths(cache_owner)
            _replace_cache_transaction(
                owner_id,
                generation_mode=mode,
                motion_context=motion,
            )
            _clear_continue_source_derivatives(data_path, remove_working=True)
        clear_full_batch_interrupt(owner_id, "ref2va")
        clear_full_batch_interrupt(owner_id, "fl2va")

        if (
            target_key is not None
            and preserved_temp is not None
            and preserved_temp.exists()
            and preserved_meta is not None
        ):
            target_mode, target_motion = target_key
            target_owner = _project_cache_owner_id(owner_id, target_mode, target_motion)
            target_data, target_manifest_path, target_manifest = _manifest_for_first(target_owner, FPS)
            target_working = _continue_source_working_path(target_data)
            target_working.parent.mkdir(parents=True, exist_ok=True)
            os.replace(preserved_temp, target_working)
            target_manifest = dict(target_manifest)
            target_manifest["source_video"] = dict(preserved_meta)
            target_manifest["sequence_mode"] = (
                "fl2va"
                if target_mode == "fl2va"
                else ("ref2va" if bool(target_motion) else "ref2va_independent")
            )
            target_manifest["updated_at"] = time.time()
            _write_json_atomic(target_manifest_path, target_manifest)
        return bool(preserved_meta is not None)
    except Exception:
        if preserved_temp is not None and preserved_temp.exists() and preserved_from is not None:
            try:
                preserved_from.parent.mkdir(parents=True, exist_ok=True)
                os.replace(preserved_temp, preserved_from)
            except Exception:
                pass
        raise
    finally:
        if preserved_temp is not None:
            try:
                preserved_temp.unlink(missing_ok=True)
            except Exception:
                pass


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3Extender": MiniMaxH3Extender,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3Extender": "MiniMax H3 Extender",
}


if getattr(PromptServer, "instance", None) is not None:
    @PromptServer.instance.routes.post("/h3_extender/project/new")
    async def h3_extender_project_new(request):
        """Start a clean Extender project while leaving node settings untouched."""
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id", "")).strip()
            if not owner_id:
                return web.json_response(
                    {"ok": False, "error": "Missing Extender node id."}, status=400
                )

            result = await asyncio.to_thread(_purge_extender_cache_for_new_project)
            clear_full_batch_interrupt(owner_id, "ref2va")
            clear_full_batch_interrupt(owner_id, "fl2va")
            return web.json_response({
                "ok": True,
                "cleanup_pending": bool(result.get("cleanup_pending", False)),
            })
        except Exception as exc:
            _LOG.exception("MiniMax H3 Extender: New Project cache reset failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.get("/h3_extender/loras")
    async def h3_extender_loras(request):
        """Return the current ComfyUI LoRA filename list for card dropdowns."""
        try:
            names = sorted(
                {str(name) for name in folder_paths.get_filename_list("loras") if str(name).strip()},
                key=lambda value: value.lower(),
            )
            return web.json_response({"ok": True, "loras": names})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc), "loras": []}, status=500)

    @PromptServer.instance.routes.post("/h3_extender/ref/upload")
    async def h3_extender_ref_upload(request):
        """Upload one image reference and store the actual pixels internally."""
        temp_path = _project_temp_root() / f"ref_upload_{uuid.uuid4().hex}.bin"
        original_name = "reference.png"
        got_file = False
        size = 0
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name != "ref_file":
                    continue
                original_name = str(part.filename or "reference.png")
                with open(temp_path, "wb") as f:
                    while True:
                        chunk = await part.read_chunk(size=PROJECT_COPY_CHUNK)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > MAX_REF_UPLOAD_BYTES:
                            raise ValueError(
                                f"MiniMax H3 Extender: reference upload exceeds {MAX_REF_UPLOAD_BYTES // (1024 * 1024)} MB."
                            )
                        f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                got_file = True
                break

            if not got_file or not temp_path.exists() or temp_path.stat().st_size <= 0:
                return web.json_response(
                    {"ok": False, "error": "No reference image was uploaded."}, status=400
                )
            try:
                ref = await asyncio.to_thread(
                    _store_uploaded_reference,
                    temp_path,
                    original_name,
                )
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
            return web.json_response({"ok": True, "ref": ref})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    @PromptServer.instance.routes.get("/h3_extender/local_media/{media_id}")
    async def h3_extender_local_media_preview(request):
        """Serve one internal clip-local media ref inline for the Refs dialog player."""
        try:
            media_id = str(request.match_info.get("media_id") or "").lower().strip()
            if not _ref_id_is_safe(media_id):
                return web.json_response({"ok": False, "error": "Invalid local media reference id."}, status=400)
            path = _local_media_path(media_id)
            if not path.exists() or not path.is_file() or path.stat().st_size <= 0:
                return web.json_response({"ok": False, "error": "Local media reference not found."}, status=404)

            kind = str(request.query.get("kind") or "").lower().strip()
            original_name = str(request.query.get("name") or "")
            guessed_type, _ = mimetypes.guess_type(original_name)
            if kind == "video" and (not guessed_type or not guessed_type.startswith("video/")):
                guessed_type = "video/mp4"
            elif kind == "audio" and (not guessed_type or not guessed_type.startswith("audio/")):
                guessed_type = "audio/mpeg"
            elif not guessed_type:
                guessed_type = "application/octet-stream"

            response = web.FileResponse(path)
            response.content_type = guessed_type
            response.headers["Content-Disposition"] = "inline"
            response.headers["Cache-Control"] = "private, max-age=3600"
            return response
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/h3_extender/continue_video/probe")
    async def h3_extender_continue_video_probe(request):
        """Return metadata for a connected native Load Video without copying it."""
        try:
            body = await request.json()
            descriptor = _probe_continue_video_file(body.get("file"))
            return web.json_response({"ok": True, "video": descriptor})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/h3_extender/continue_video/source")
    async def h3_extender_continue_video_source(request):
        """Stream the native Clip 0 source for the frame-reference picker.

        The file remains disk-backed; the browser seeks/decodes only what it
        needs and the Extender never materializes the full source in RAM.
        """
        try:
            path = _resolve_continue_video_selected_file(request.query.get("file"))
            guessed_type, _ = mimetypes.guess_type(path.name)
            response = web.FileResponse(path)
            response.content_type = guessed_type if guessed_type and guessed_type.startswith("video/") else "video/mp4"
            response.headers["Content-Disposition"] = "inline"
            response.headers["Cache-Control"] = "private, max-age=3600"
            return response
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/h3_extender/continue_video/reset_cache")
    async def h3_extender_continue_video_reset_cache(request):
        """Immediately discard the causal generated chain when Clip 0 changes.

        This prevents a newly selected source from being saved together with an
        old incompatible latent/preview cache before the next Queue. The immutable
        source file in the content-addressed media store is never deleted here.
        """
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)

            found = _clear_continue_mode_caches(owner_id, preserve_for=None)
            return web.json_response({"ok": True, "found": bool(found)})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/h3_extender/continue_video/invalidate_modes")
    async def h3_extender_continue_video_invalidate_modes(request):
        """Invalidate all generated mode caches while preserving normalized Clip 0."""
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)
            target_mode = _normalize_generation_mode(body.get("generation_mode") or "ref2va")
            target_motion = bool(body.get("motion_context", True))
            preserved = _clear_continue_mode_caches(
                owner_id,
                preserve_for=(target_mode, target_motion),
            )
            return web.json_response({
                "ok": True,
                "source_preserved": bool(preserved),
                "generation_mode": target_mode,
                "motion_context": bool(target_motion),
            })
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/h3_extender/local_media/upload")
    async def h3_extender_local_media_upload(request):
        """Upload one clip-local video/audio reference into the internal media store."""
        temp_path = _project_temp_root() / f"local_media_upload_{uuid.uuid4().hex}.bin"
        original_name = "local_ref.bin"
        kind = ""
        got_file = False
        size = 0
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "kind":
                    kind = (await part.text()).strip().lower()
                    continue
                if part.name != "media_file":
                    continue
                original_name = str(part.filename or "local_ref.bin")
                with open(temp_path, "wb") as f:
                    while True:
                        chunk = await part.read_chunk(size=PROJECT_COPY_CHUNK)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > MAX_LOCAL_MEDIA_UPLOAD_BYTES:
                            raise ValueError(
                                f"MiniMax H3 Extender: local media upload exceeds {MAX_LOCAL_MEDIA_UPLOAD_BYTES // (1024 * 1024)} MB."
                            )
                        f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                got_file = True
            if kind not in {"video", "audio"}:
                return web.json_response({"ok": False, "error": "Local media kind must be video or audio."}, status=400)
            if not got_file or not temp_path.exists() or temp_path.stat().st_size <= 0:
                return web.json_response({"ok": False, "error": "No local media file was uploaded."}, status=400)
            try:
                media = await asyncio.to_thread(_store_uploaded_media, temp_path, original_name, kind)
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
            return web.json_response({"ok": True, "media": media})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    @PromptServer.instance.routes.post("/h3_extender/ref/edit")
    async def h3_extender_ref_edit(request):
        """Apply simple photographic adjustments to an internal reference."""
        try:
            body = await request.json()
            source_id = str(body.get("source_id") or body.get("ref_id") or "").lower().strip()
            if not _ref_id_is_safe(source_id):
                return web.json_response(
                    {"ok": False, "error": "Invalid source reference id."}, status=400
                )

            ref = await asyncio.to_thread(
                _edit_internal_reference,
                source_id,
                str(body.get("original_name") or "reference.png"),
                body.get("brightness", 100),
                body.get("contrast", 100),
                body.get("saturation", 100),
                body.get("external_signature", ""),
            )
            return web.json_response({"ok": True, "ref": ref})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/h3_extender/ref/image")
    async def h3_extender_ref_image(request):
        """Serve an internally managed reference thumbnail/full preview."""
        ref_id = str(request.query.get("id", "")).lower().strip()
        if not _ref_id_is_safe(ref_id):
            return web.Response(status=400, text="Invalid reference id.")
        path = _ref_path(ref_id)
        if not path.exists():
            return web.Response(status=404, text="Reference image not found.")
        return web.FileResponse(
            path,
            headers={
                "Content-Type": "image/png",
                "Cache-Control": "public, max-age=31536000, immutable",
            },
        )

    @PromptServer.instance.routes.get("/h3_extender/fl2va/continuity_meta")
    async def h3_extender_fl2va_continuity_meta(request):
        """Return the tiny continuity signature without opening/hash-reading the PNG."""
        owner_id = str(request.query.get("owner_id") or "").strip()
        clip_id = str(request.query.get("clip_id") or "").strip()
        if not owner_id or not clip_id:
            return web.json_response({"found": False, "reason": "missing_id"}, status=400)
        meta = fl2va_continuity_meta(owner_id, clip_id)
        if not meta:
            return web.json_response({"found": False})
        return web.json_response({
            "found": True,
            "signature": str(meta.get("signature") or ""),
            "frame_index": int(meta.get("frame_index", -1)),
            "frame_count": int(meta.get("frame_count", 0)),
        })

    @PromptServer.instance.routes.get("/h3_extender/fl2va/last_frame")
    async def h3_extender_fl2va_last_frame(request):
        """Serve an already decoded FL2VA continuity frame with signature caching."""
        owner_id = str(request.query.get("owner_id") or "").strip()
        clip_id = str(request.query.get("clip_id") or "").strip()
        if not owner_id or not clip_id:
            return web.Response(status=400, text="Missing owner_id or clip_id.")
        path = fl2va_last_frame_path(owner_id, clip_id)
        meta = fl2va_continuity_meta(owner_id, clip_id)
        if not path.exists() or path.stat().st_size <= 0 or not meta:
            return web.Response(
                status=404, text="FL2VA continuity frame not decoded yet.",
                headers={"Cache-Control": "no-store, max-age=0"},
            )
        signature = str(meta.get("signature") or "")
        requested_version = str(request.query.get("v") or "")
        immutable = bool(signature and requested_version == signature)
        headers = {
            "Content-Type": "image/png",
            "Cache-Control": (
                "public, max-age=31536000, immutable"
                if immutable
                else "public, max-age=0, must-revalidate"
            ),
        }
        if signature:
            headers["ETag"] = f'"{signature}"'
        return web.FileResponse(path, headers=headers)

    @PromptServer.instance.routes.post("/h3_extender/project/prepare_save")
    async def h3_extender_project_prepare_save(request):
        """Build a portable .ext archive without buffering the cache in RAM."""
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id", "")).strip()
            if not owner_id:
                return web.json_response(
                    {"ok": False, "error": "Missing Extender node id."}, status=400
                )
            project_payload = body.get("project", {})
            if not isinstance(project_payload, dict):
                return web.json_response(
                    {"ok": False, "error": "Invalid project metadata."}, status=400
                )

            _cleanup_project_downloads()
            filename = _project_filename(body.get("project_name", "MiniMax_H3_Project"))
            token = uuid.uuid4().hex
            temp_path = _project_temp_root() / f"download_{token}.ext"

            try:
                archive_meta = await asyncio.to_thread(
                    _build_project_archive,
                    owner_id,
                    filename,
                    project_payload,
                    temp_path,
                )
            except Exception as exc:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return web.json_response(
                    {"ok": False, "error": str(exc)}, status=500
                )

            _PROJECT_DOWNLOADS[token] = {
                "path": str(temp_path),
                "filename": filename,
                "created_at": time.time(),
            }
            return web.json_response({
                "ok": True,
                "token": token,
                "filename": filename,
                "size_bytes": int(temp_path.stat().st_size),
                "cache": archive_meta.get("cache", {}),
                "references": archive_meta.get("references", {}),
            })
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.get("/h3_extender/project/download")
    async def h3_extender_project_download(request):
        """Stream a prepared .ext directly to the browser, then remove the temp file."""
        _cleanup_project_downloads()
        token = str(request.query.get("token", "")).strip()
        info = _PROJECT_DOWNLOADS.pop(token, None)
        if not info:
            return web.Response(status=404, text="Project download expired or was not found.")

        path = Path(info["path"])
        if not path.exists():
            return web.Response(status=404, text="Project file no longer exists.")

        filename = _project_filename(info.get("filename", "MiniMax_H3_Project.ext"))
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(path.stat().st_size),
                "Cache-Control": "no-store",
            },
        )
        try:
            await response.prepare(request)
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(PROJECT_COPY_CHUNK)
                    if not chunk:
                        break
                    await response.write(chunk)
            await response.write_eof()
            return response
        finally:
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass

    @PromptServer.instance.routes.post("/h3_extender/project/load")
    async def h3_extender_project_load(request):
        """Import a .ext into the cache owned by the Extender node making the request."""
        upload_path = _project_temp_root() / f"upload_{uuid.uuid4().hex}.ext"
        owner_id = ""
        original_name = ""
        got_file = False
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "owner_id":
                    owner_id = (await part.text()).strip()
                elif part.name == "project_file":
                    original_name = str(part.filename or "project.ext")
                    with open(upload_path, "wb") as f:
                        while True:
                            chunk = await part.read_chunk(size=PROJECT_COPY_CHUNK)
                            if not chunk:
                                break
                            f.write(chunk)
                        f.flush()
                        os.fsync(f.fileno())
                    got_file = True

            if not owner_id:
                return web.json_response(
                    {"ok": False, "error": "Missing Extender node id."}, status=400
                )
            if not got_file or not upload_path.exists():
                return web.json_response(
                    {"ok": False, "error": "No .ext project file was uploaded."}, status=400
                )

            try:
                imported = await asyncio.to_thread(
                    _import_project_archive,
                    owner_id,
                    upload_path,
                )
            except zipfile.BadZipFile:
                return web.json_response(
                    {"ok": False, "error": "The selected .ext file is not a valid project archive."},
                    status=400,
                )
            except Exception as exc:
                return web.json_response(
                    {"ok": False, "error": str(exc)}, status=400
                )

            imported["ok"] = True
            imported["source_filename"] = original_name
            return web.json_response(imported)
        finally:
            try:
                upload_path.unlink(missing_ok=True)
            except Exception:
                pass
