"""
MiniMax H3 Motion Context - disk-backed sequential chain (v13 clean).

Two-node design:
  * MiniMax H3 Motion Context Disk Join
  * MiniMax H3 Motion Context Disk Final Decode

Goals:
  * full_batch and clip_by_clip workflows with the SAME graph
  * validated clips never require their sampler branch again
  * one .h3cache + one .json per chain, stored in this custom-node folder/cache
  * rerendering truncates/reuses the cache tail instead of creating files forever
  * cached LATENT output is memory-mapped/lazy; validated prefix does not fill RAM
  * final export decodes one seam pair at a time and streams to ffmpeg

The v10 RAM Motion Context conditioning and its validated seam corrections remain
unchanged. This module only changes persistence/execution and final streaming.
"""

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

import numpy as np
import torch
import comfy.nested_tensor
import comfy.utils

try:
    from aiohttp import web
    from server import PromptServer
except Exception:  # static tests outside ComfyUI
    web = None
    PromptServer = None

try:
    import folder_paths
except Exception:  # static tests outside ComfyUI
    folder_paths = None

from .face_refine_delivery import capture_final_decode
from .seam_light import stabilize_seam

from .motion_context_ram import (
    FPS,
    _audio_exact_frames,
    _audio_t_for_frames,
    _auto_early_seam_shift,
    _frames_from_video_t,
    _luma_map,
    _luma_stats,
    _pixel_frames,
    _steps_for_frames,
    _streams_from_latent,
)

BUILD = "motion-context-disk-v3.2.1"
PREVIEW_AUDIO_MODE = "pcm_single_aac_gain_chain_v3_entry_ramp"
CACHE_VERSION = 12
PREVIEW_ROTATION_SLOTS = 3

# The browser/live-preview cache remains a neutral H.264 convenience cache.
# Full Batch final output uses a separate per-clip cache encoded directly with
# the Final Decode codec/CRF/preset selected when the batch starts. Final Decode
# then performs video stream-copy concat only; it never transcodes an already
# compressed clip to another video profile.
FULL_BATCH_H264_CACHE_CRF = 17
FULL_BATCH_H264_CACHE_PRESET = "fast"
FULL_BATCH_H264_CACHE_PROFILE = "h264_preview_crf17_fast_v2"
FULL_BATCH_FINAL_PROFILE_VERSION = 1
FULL_BATCH_FINAL_CACHE_VERSION = 1


def normalize_full_batch_export_profile(profile=None, *, codec="H.264", crf=17, preset="fast"):
    raw = profile if isinstance(profile, dict) else {}
    wanted_codec = str(raw.get("codec", codec) or codec)
    if wanted_codec not in {"H.264", "H.264 CPU (libx264)", "H.265 / HEVC", "FFV1 lossless"}:
        wanted_codec = "H.264"
    try:
        wanted_crf = max(0, min(51, int(raw.get("crf", crf))))
    except Exception:
        wanted_crf = int(crf)
    wanted_preset = str(raw.get("preset", preset) or preset)
    if wanted_preset not in {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"}:
        wanted_preset = "fast"
    return {
        "version": int(FULL_BATCH_FINAL_PROFILE_VERSION),
        "codec": wanted_codec,
        "crf": int(wanted_crf),
        "preset": wanted_preset,
    }


def _full_batch_export_profile_signature(profile):
    normalized = normalize_full_batch_export_profile(profile)
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def _full_batch_export_profile_extension(profile):
    normalized = normalize_full_batch_export_profile(profile)
    return "mkv" if normalized["codec"] == "FFV1 lossless" else "mp4"


def _final_segment_cache_dir(data_path):
    path = Path(data_path).with_suffix(".final.video")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ref2va_final_segment_cache_path(data_path, index, profile):
    ext = _full_batch_export_profile_extension(profile)
    return _final_segment_cache_dir(data_path) / f"ref2va_{int(index):04d}.{ext}"


def _color_adjustment_signature(value):
    c = _normalize_color_adjustment(value) if "_normalize_color_adjustment" in globals() else (value or {})
    raw = json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")
    import hashlib
    return hashlib.sha256(raw).hexdigest()


# Full-batch soft-interrupt requests are intentionally process-local. The
# browser asks the currently running Extender node to stop *after* the active
# clip has been safely written to disk; the execution worker polls this tiny
# registry only at clip boundaries. Disk-backed checkpoint state itself lives
# in the manifest, so a later restart does not depend on this in-memory flag.
_FULL_BATCH_INTERRUPT_LOCK = threading.Lock()
_FULL_BATCH_INTERRUPT_REQUESTS = set()


def _request_bool(value, default=True):
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    text = str(value).strip().lower()
    if text in {"0", "false", "off", "no"}:
        return False
    if text in {"1", "true", "on", "yes"}:
        return True
    return bool(default)


def _extender_runtime_mode(generation_mode="ref2va", motion_context=True):
    mode = str(generation_mode or "ref2va").lower().strip()
    if mode == "fl2va":
        return "fl2va"
    if mode == "ref2va_independent" or not bool(motion_context):
        return "ref2va_independent"
    return "ref2va"


def _extender_cache_owner_id(owner_id, generation_mode="ref2va", motion_context=True):
    mode = _extender_runtime_mode(generation_mode, motion_context)
    if mode == "fl2va":
        from .fl2va_engine import cache_owner_id
        return cache_owner_id(owner_id)
    if mode == "ref2va_independent":
        from .ref2va_independent import cache_owner_id
        return cache_owner_id(owner_id)
    return f"extender_{_safe_name(owner_id)}"


def _copy_path_to_temp(source, suffix=""):
    source = Path(source)
    if not source.exists():
        return None
    token = uuid.uuid4().hex[:10]
    temp = source.with_name(source.name + f".bootstrap_{token}{suffix}")
    if source.is_dir():
        shutil.copytree(source, temp)
    else:
        shutil.copy2(source, temp)
    return temp


def _prefix_validated_ids(clip_entries):
    out = []
    for item in clip_entries:
        if not bool(item.get("validated", False)):
            break
        clip_id = str(item.get("id") or "").strip()
        if not clip_id:
            break
        out.append(clip_id)
    return out


def _bootstrap_ref2va_manifest(manifest, runtime_mode, clip_entries):
    manifest = dict(manifest or {})
    source_sequence_mode = str(manifest.get("sequence_mode") or "ref2va").lower().strip()
    source_checkpoint_interrupted = bool(manifest.get("batch_interrupted", False))
    source_checkpoint_snapshot_count = int(manifest.get("batch_snapshot_count", 0) or 0)
    source_checkpoint_total_clips = int(manifest.get("batch_total_clips", 0) or 0)
    source_segments = [dict(x) for x in manifest.get("segments", [])]
    clip_entries = [
        {"id": str(x.get("id") or "").strip(), "validated": bool(x.get("validated", False))}
        for x in (clip_entries or [])
        if str(x.get("id") or "").strip()
    ]
    clip_order = [x["id"] for x in clip_entries]
    validated_lookup = {x["id"]: bool(x.get("validated", False)) for x in clip_entries}
    prefix_ids = set(_prefix_validated_ids(clip_entries))

    if runtime_mode == "ref2va_independent":
        source_ids = [str(x) for x in list(manifest.get("extender_clip_ids") or [])]
        rebuilt = []
        for idx, seg in enumerate(source_segments):
            desc = dict(seg)
            clip_id = str(desc.get("clip_id") or "").strip()
            if not clip_id and idx < len(source_ids):
                clip_id = str(source_ids[idx] or "").strip()
            if not clip_id and idx < len(clip_order):
                clip_id = clip_order[idx]
            if not clip_id:
                continue
            desc["clip_id"] = clip_id
            desc["validated"] = bool(validated_lookup.get(clip_id, desc.get("validated", False)))

            # Motion ON stores the full causal latent geometry in ``frames`` and
            # removes ``trim_frames`` only when producing the visible corrected
            # video/audio segment.  Motion OFF is random-access and has no causal
            # trim, so preserve both geometries explicitly when crossing ON->OFF:
            # ``source_frames`` remains the VideoVAE/audio-latent decode size,
            # while ``frames`` becomes the actual visible timeline duration.
            # ``visible_offset`` lets a later cache repair crop a full source
            # decode instead of silently reintroducing the overlap frames.
            if source_sequence_mode != "ref2va_independent":
                source_frames = int(desc.get("frames", 0) or 0)
                source_trim = int(desc.get("trim_frames", 0) or 0)
                visible_frames = int(source_frames - source_trim)
                if source_frames <= 0 or source_trim < 0 or visible_frames <= 0:
                    raise ValueError(
                        "MiniMax H3 Extender: invalid causal frame geometry while "
                        f"bootstrapping Motion OFF (frames={source_frames}, trim={source_trim})."
                    )
                desc["source_frames"] = int(source_frames)
                desc["source_trim_frames"] = int(source_trim)
                desc["visible_offset"] = int(source_trim)
                desc["frames"] = int(visible_frames)
                desc["trim_frames"] = 0
            rebuilt.append(desc)
        manifest["segments"] = rebuilt
        manifest["sequence_mode"] = "ref2va_independent"
        manifest["extender_clip_ids"] = [str(x.get("clip_id") or "") for x in rebuilt if str(x.get("clip_id") or "")]
    else:
        by_clip_id = {}
        source_ids = [str(x) for x in list(manifest.get("extender_clip_ids") or [])]
        for idx, seg in enumerate(source_segments):
            desc = dict(seg)
            clip_id = str(desc.get("clip_id") or "").strip()
            if not clip_id and idx < len(source_ids):
                clip_id = str(source_ids[idx] or "").strip()
            if clip_id:
                desc["clip_id"] = clip_id
                by_clip_id[clip_id] = desc
        rebuilt = []
        for clip_id in clip_order:
            desc = by_clip_id.get(clip_id)
            if desc is None:
                break
            item = dict(desc)
            item["clip_id"] = clip_id
            item["validated"] = clip_id in prefix_ids
            rebuilt.append(item)
        manifest["segments"] = rebuilt
        manifest["sequence_mode"] = "ref2va"
        manifest["extender_clip_ids"] = [str(x.get("clip_id") or "") for x in rebuilt]

    # Recompute from the target-mode descriptor semantics.  In particular, an
    # ON->OFF bridge must count only the already-visible continuation frames,
    # not the overlap still present in each source latent.
    manifest["final_frame_count"] = _final_frame_count(manifest.get("segments", []))
    manifest["updated_at"] = time.time()
    manifest["batch_in_progress"] = False
    if source_checkpoint_interrupted:
        # A Motion ON/OFF toggle is not a new generation run. Preserve an
        # explicit user Interrupt checkpoint so COMPUTED keeps its exact
        # checkpoint semantics after crossing the Ref2VA motion toggle.
        manifest["batch_interrupted"] = True
        manifest["batch_snapshot_count"] = int(source_checkpoint_snapshot_count)
        if source_checkpoint_total_clips > 0:
            manifest["batch_total_clips"] = int(source_checkpoint_total_clips)
    else:
        manifest["batch_interrupted"] = False
        manifest.pop("batch_snapshot_count", None)
        manifest.pop("batch_total_clips", None)
    return manifest


def _bootstrap_ref2va_motion_on_to_independent_video_dir(source_data, normalized_manifest):
    """Build Motion-OFF random-access sidecars from Motion-ON caches without VAE.

    Causal Ref2VA stores the neutral H.264 per-clip preview inside the .h3cache
    as ``decoded_mp4_blob`` and exact-final Full-Batch files as
    ``.final.video/ref2va_XXXX.<ext>``. Independent Ref2VA expects both caches
    in ``.fl2va.video`` under stable clip-id names. Materialize/remap those
    existing encoded bytes only; never decode or re-encode them here.
    """
    source_data = Path(source_data)
    token = uuid.uuid4().hex[:10]
    staged_dir = source_data.with_name(source_data.name + f".bootstrap_random_video_{token}.tmp")
    staged_dir.mkdir(parents=True, exist_ok=False)
    source_final_dir = source_data.with_suffix(".final.video")
    copied_any = False
    try:
        for idx, desc in enumerate(normalized_manifest.get("segments", [])):
            clip_id = str(desc.get("clip_id") or "").strip()
            if not clip_id:
                continue
            safe_id = _safe_name(clip_id)

            blob = desc.get("decoded_mp4_blob")
            if isinstance(blob, dict) and "offset" in blob and "nbytes" in blob:
                preview_target = staged_dir / f"{safe_id}.mp4"
                _copy_blob_to_file(source_data, blob, preview_target)
                copied_any = True

            # Preserve the exact-final bitstream produced during the causal
            # Full Batch, simply renaming it to the random-access clip-id form.
            if source_final_dir.exists():
                matches = sorted(source_final_dir.glob(f"ref2va_{idx:04d}.*"))
                for source_final in matches:
                    if not source_final.is_file() or source_final.stat().st_size <= 0:
                        continue
                    final_target = staged_dir / f"{safe_id}.final{source_final.suffix}"
                    shutil.copy2(source_final, final_target)
                    copied_any = True
                    # Independent Ref2VA has no handoff frame trimming. The
                    # causal final cache covers this clip's full visible frame
                    # count, so make its existing cache metadata compatible with
                    # the random-access cache validator.
                    desc["final_video_visible_frames"] = int(desc.get("frames", 0) or 0)
                    break

        return staged_dir if copied_any else None
    except Exception:
        shutil.rmtree(staged_dir, ignore_errors=True)
        raise


def _full_batch_interrupt_key(owner_id, generation_mode="ref2va"):
    mode = "fl2va" if str(generation_mode or "ref2va").lower() == "fl2va" else "ref2va"
    return str(owner_id), mode


def clear_full_batch_interrupt(owner_id, generation_mode="ref2va"):
    key = _full_batch_interrupt_key(owner_id, generation_mode)
    with _FULL_BATCH_INTERRUPT_LOCK:
        _FULL_BATCH_INTERRUPT_REQUESTS.discard(key)


def request_full_batch_interrupt(owner_id, generation_mode="ref2va"):
    key = _full_batch_interrupt_key(owner_id, generation_mode)
    with _FULL_BATCH_INTERRUPT_LOCK:
        _FULL_BATCH_INTERRUPT_REQUESTS.add(key)


def full_batch_interrupt_requested(owner_id, generation_mode="ref2va", *, consume=False):
    key = _full_batch_interrupt_key(owner_id, generation_mode)
    with _FULL_BATCH_INTERRUPT_LOCK:
        found = key in _FULL_BATCH_INTERRUPT_REQUESTS
        if found and consume:
            _FULL_BATCH_INTERRUPT_REQUESTS.discard(key)
    return bool(found)


def _video_output_from_path(path):
    """Wrap a finished video file as a native ComfyUI VIDEO output.

    The Final Decode already produced the persistent final container on disk.
    This helper simply exposes that file to downstream video-aware nodes
    (upscalers, transcoders, Save Video, etc.) without any second decode or
    frame copy.
    """
    source = str(Path(path).resolve())
    last_error = None
    import_paths = (
        ("comfy_api.latest._input_impl.video_types", "VideoFromFile"),
        ("comfy_api.latest.input_impl.video_types", "VideoFromFile"),
    )
    for module_name, attr in import_paths:
        try:
            module = __import__(module_name, fromlist=[attr])
            factory = getattr(module, attr)
            return factory(source)
        except Exception as exc:
            last_error = exc
            continue
    raise RuntimeError(
        "Disk Final Decode: native VIDEO output is unavailable in this ComfyUI "
        f"build ({last_error}). Update ComfyUI core video support to use the "
        "Final Decode VIDEO output."
    )


class _FinalDecodeNativeProgress:
    """Native ComfyUI progress bound to the *currently executing* Final Decode node.

    We deliberately drive both paths used by recent ComfyUI versions:
      1. comfy.utils.ProgressBar -> normal global progress hook / legacy progress event
      2. comfy_execution.progress registry -> native per-node progress_state

    The registry path is optional so the custom node remains import-compatible with
    older ComfyUI versions.  No custom JS or websocket event is involved.
    """

    def __init__(self, unique_id, total):
        self.total = max(1, int(total))
        self.value = 0
        self.registry = None

        # The execution context is the authoritative runtime node id.  UNIQUE_ID is
        # retained as a fallback for older executors / direct tests.
        context_node_id = None
        try:
            from comfy_execution.utils import get_executing_context

            ctx = get_executing_context()
            context_node_id = getattr(ctx, "node_id", None) if ctx is not None else None
        except Exception:
            context_node_id = None

        raw_node_id = context_node_id if context_node_id is not None else unique_id
        self.node_id = None if raw_node_id is None else str(raw_node_id)

        try:
            self.pbar = comfy.utils.ProgressBar(self.total, node_id=self.node_id)
        except TypeError:
            # Compatibility with older ComfyUI ProgressBar signatures.
            self.pbar = comfy.utils.ProgressBar(self.total)

        try:
            from comfy_execution.progress import get_progress_state

            self.registry = get_progress_state()
            if self.node_id is not None:
                self.registry.start_progress(self.node_id)
        except Exception:
            self.registry = None

        # Send a non-zero first state immediately, before the first long VAE decode.
        self.update_absolute(1)

    def update_absolute(self, value):
        value = max(0, min(int(value), self.total))
        if value < self.value:
            return
        self.value = value

        # This is the exact native ProgressBar API sampler callbacks use.
        self.pbar.update_absolute(self.value, self.total)

        # On current ComfyUI, the inline node bar is sourced from progress_state.
        # Drive it explicitly as well; this is harmless if the global hook already
        # updated the same registry entry.
        if self.registry is not None and self.node_id is not None:
            try:
                self.registry.update_progress(
                    self.node_id, self.value, self.total, None
                )
            except Exception:
                pass

    def advance(self, units=1):
        self.update_absolute(self.value + max(0, int(units)))

    def finish(self):
        self.update_absolute(self.total)
        if self.registry is not None and self.node_id is not None:
            try:
                self.registry.finish_progress(self.node_id)
            except Exception:
                pass


CACHE_TYPE = "H3_MOTION_DISK_CACHE"
_LOG = logging.getLogger("minimax_h3_tail_from_latent.motion_context_disk")

_NODE_DIR = Path(__file__).resolve().parent
_CACHE_ROOT = _NODE_DIR / "cache"
_DATA_MAGIC = b"H3MCACHE12\x00"
_DATA_START = len(_DATA_MAGIC)
_AUDIO_CACHE_MAGIC = b"H3MAUDIO1\x00"
_AUDIO_CACHE_START = len(_AUDIO_CACHE_MAGIC)

_DTYPE_MAP = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}
# Float8 names exist only on recent torch builds.
for _name in (
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"
):
    _dt = getattr(torch, _name, None)
    if _dt is not None:
        _DTYPE_MAP[_name] = _dt


def _safe_name(value):
    value = str(value or "").strip()
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return value or "h3_chain"


def _ensure_cache_root():
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return _CACHE_ROOT


def _chain_paths(owner_id):
    root = _ensure_cache_root()
    stem = "chain_" + _safe_name(owner_id)
    return root / f"{stem}.h3cache", root / f"{stem}.json"


def _decoded_audio_cache_path(data_path):
    return Path(data_path).with_suffix(".audio.h3cache")


def _new_audio_cache_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(_AUDIO_CACHE_MAGIC)
        f.flush()
        os.fsync(f.fileno())


def _ensure_audio_cache_file(path):
    path = Path(path)
    if not path.exists():
        _new_audio_cache_file(path)
        return
    with open(path, "rb") as f:
        magic = f.read(_AUDIO_CACHE_START)
    if magic != _AUDIO_CACHE_MAGIC:
        raise ValueError(f"H3 decoded audio cache: invalid cache data file: {path}")


def _write_json_atomic(path, payload):
    """Durably replace one JSON file without sharing a fixed temp filename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        data = json.dumps(payload, ensure_ascii=False, indent=2)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _dtype_name(tensor):
    return str(tensor.dtype).replace("torch.", "")


def _dtype_from_name(name):
    dt = _DTYPE_MAP.get(str(name))
    if dt is None:
        raise ValueError(f"H3 Disk Cache: unsupported tensor dtype '{name}'.")
    return dt


def _new_data_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(_DATA_MAGIC)
        f.flush()
        os.fsync(f.fileno())


def _ensure_data_file(path):
    path = Path(path)
    if not path.exists():
        _new_data_file(path)
        return
    with open(path, "rb") as f:
        magic = f.read(_DATA_START)
    if magic != _DATA_MAGIC:
        raise ValueError(f"H3 Disk Cache: invalid cache data file: {path}")


def _geometry(video, audio):
    return {
        "video_batch": int(video.shape[0]),
        "video_channels": int(video.shape[1]),
        "video_h": int(video.shape[3]),
        "video_w": int(video.shape[4]),
        "audio_batch": int(audio.shape[0]),
        "audio_channels": int(audio.shape[1]),
        "audio_planes": int(audio.shape[2]),
    }


def _validate_batch_one(video, audio):
    if int(video.shape[0]) != 1 or int(audio.shape[0]) != 1:
        raise ValueError("MiniMax H3 Disk Join supports batch size 1 only.")


def _validate_geometry(manifest, video, audio):
    current = _geometry(video, audio)
    expected = manifest.get("geometry")
    if expected is not None and current != expected:
        raise ValueError(
            "MiniMax H3 Disk Join: latent geometry changed between clips. "
            f"Expected {expected}, got {current}."
        )


def _final_frame_count(segments):
    if not segments:
        return 0
    total = int(segments[0]["frames"])
    for desc in segments[1:]:
        total += int(desc["frames"]) - int(desc["trim_frames"])
    return int(total)


def _segment_end(desc):
    return int(desc["segment_end"])


def _segment_start(desc):
    return int(desc["video"]["offset"])


def _recover_manifest(data_path, manifest_path, manifest):
    """Recover a safe prefix after an interrupted tail rewrite."""
    data_path = Path(data_path)
    manifest_path = Path(manifest_path)
    _ensure_data_file(data_path)
    size = int(data_path.stat().st_size)
    good = []
    for desc in manifest.get("segments", []):
        try:
            start = _segment_start(desc)
            end = _segment_end(desc)
            if start < _DATA_START or end < start or end > size:
                break
            good.append(desc)
        except Exception:
            break

    if len(good) != len(manifest.get("segments", [])):
        fixed = dict(manifest)
        fixed["segments"] = [dict(x) for x in good]
        fixed["final_frame_count"] = _final_frame_count(good)
        fixed["updated_at"] = time.time()
        _write_json_atomic(manifest_path, fixed)
        manifest = fixed
        _LOG.warning(
            "H3 Disk Cache recovered %d valid clip(s) after incomplete tail write.",
            len(good),
        )
    return manifest


_STALE_INDEPENDENT_WARNED = set()


def _embedded_decoded_pcm(desc):
    meta = desc.get("decoded_audio")
    return (
        isinstance(meta, dict)
        and meta.get("storage") != "audio_cache"
        and isinstance(meta.get("waveform"), dict)
    )


def _byte_range(spec):
    """(start, end) of an offset/nbytes spec, or None when it is malformed."""
    try:
        start, nbytes = int(spec["offset"]), int(spec["nbytes"])
    except (KeyError, TypeError, ValueError):
        return None
    return (start, start + nbytes) if nbytes > 0 else None


def _drop_stale_independent_derivatives(data_path, manifest):
    """Ignore Motion ON leftovers that an older compaction left dangling.

    Independent Ref2VA never writes ``decoded_mp4_blob`` itself; a blob, like
    embedded PCM, can only be inherited from Motion ON. Up to v3.1.1,
    compaction rewrote the latent file as its header plus the video/audio
    latents only, but kept the offsets of those inherited entries. After such
    a compaction every byte belongs to a latent, so a stale offset either lies
    outside the file or overlaps a latent. Each entry is judged on its own
    byte range: it is kept only when it lies inside the file after the header
    and overlaps no video/audio latent (PCM must not overlap a kept blob
    either); a blob must also still start with an MP4 ``ftyp`` box. One
    unreadable entry never removes the others. Both are derived caches rebuilt
    from latents. Only the returned manifest changes; the next regular manifest
    write persists it.
    """
    segments = manifest.get("segments") or []
    if not any(
        isinstance(desc.get("decoded_mp4_blob"), dict) or _embedded_decoded_pcm(desc)
        for desc in segments
    ):
        return manifest
    size = int(Path(data_path).stat().st_size)
    latents = [
        span
        for desc in segments
        for key in ("video", "audio")
        if isinstance(desc.get(key), dict)
        for span in [_byte_range(desc[key])]
        if span is not None
    ]

    def free_range(span, occupied):
        return (
            span is not None
            and span[0] >= _DATA_START
            and span[1] <= size
            and not any(span[0] < other[1] and other[0] < span[1] for other in occupied)
        )

    cleaned = [dict(desc) for desc in segments]
    kept_blobs = []
    with open(data_path, "rb") as fh:
        for item in cleaned:
            blob = item.get("decoded_mp4_blob")
            if not isinstance(blob, dict):
                continue
            span = _byte_range(blob)
            valid = free_range(span, latents) and span[1] - span[0] >= 8
            if valid:
                try:
                    fh.seek(span[0] + 4)
                    valid = fh.read(4) == b"ftyp"
                except OSError:
                    valid = False
            if valid:
                kept_blobs.append(span)
            else:
                item.pop("decoded_mp4_blob", None)
                item.pop("latent_end", None)
    for item in cleaned:
        if not _embedded_decoded_pcm(item):
            continue
        span = _byte_range(item["decoded_audio"]["waveform"])
        if not free_range(span, latents + kept_blobs):
            item.pop("decoded_audio", None)
    if cleaned == segments:
        return manifest
    key = str(Path(data_path).resolve())
    if key not in _STALE_INDEPENDENT_WARNED:
        _STALE_INDEPENDENT_WARNED.add(key)
        _LOG.warning(
            "H3 independent Ref2VA cache: ignoring stale derived preview/PCM offsets "
            "left by an earlier compaction; they will be rebuilt from latents."
        )
    fixed = dict(manifest)
    fixed["segments"] = cleaned
    return fixed


def _load_manifest_from_paths(data_path, manifest_path):
    data_path = Path(data_path)
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("version", -1)) != CACHE_VERSION:
        raise ValueError(
            f"H3 Disk Cache version {manifest.get('version')} is incompatible; "
            f"expected {CACHE_VERSION}."
        )
    manifest = _recover_manifest(data_path, manifest_path, manifest)
    if str(manifest.get("sequence_mode") or "").lower() == "ref2va_independent":
        manifest = _drop_stale_independent_derivatives(data_path, manifest)
    return manifest


def _load_manifest(cache):
    if not isinstance(cache, dict):
        raise ValueError("MiniMax H3 Disk Cache: invalid cache handle.")
    data_path = Path(cache["data_path"])
    manifest_path = Path(cache["manifest_path"])
    manifest = _load_manifest_from_paths(data_path, manifest_path)
    if manifest is None:
        raise FileNotFoundError(f"H3 Disk Cache manifest not found: {manifest_path}")
    return data_path, manifest_path, manifest


def _make_handle(
    data_path, manifest_path, manifest, run_mode, stop=False, status="", next_index=None,
    previous_cache=None,
):
    if next_index is None:
        next_index = len(manifest.get("segments", []))
    handle = {
        "version": CACHE_VERSION,
        "data_path": str(Path(data_path).resolve()),
        "manifest_path": str(Path(manifest_path).resolve()),
        "run_mode": str(run_mode),
        "stop": bool(stop),
        "next_index": int(next_index),
        "status": str(status),
    }
    # The Extender knows the configured timeline length. Disk Join must not
    # drop it when rebuilding the handle: Final Decode needs it to tell the
    # last Clip-by-Clip candidate from an intermediate preview. Standalone
    # Disk Join chains without a known total retain the fail-safe behavior.
    if isinstance(previous_cache, dict):
        try:
            total = int(previous_cache.get("project_total_clips") or 0)
        except (TypeError, ValueError):
            total = 0
        if total > 0:
            handle["project_total_clips"] = total
    # Preserve weak runtime context when a Disk Join extends an Extender
    # handle. A standalone latent-only Disk Join cannot supply MODEL/CLIP.
    if getattr(previous_cache, "_face_refine_refs", None) is not None:
        runtime_handle = type(previous_cache)(handle)
        runtime_handle._face_refine_refs = previous_cache._face_refine_refs
        if getattr(previous_cache, "_face_refine_lease", None) is not None:
            runtime_handle._face_refine_lease = previous_cache._face_refine_lease
        handle = runtime_handle
    return handle


def _cache_size_mb(data_path, manifest_path):
    total = 0
    data_path = Path(data_path)
    preview_path = data_path.with_suffix(".preview.mp4")
    preview_video_path = data_path.with_suffix(".preview.video.mp4")
    audio_cache_path = _decoded_audio_cache_path(data_path)
    source_working_path = data_path.with_suffix(".source.mkv")
    source_preview_path = data_path.with_suffix(".source.preview.video.mp4")
    for p in (
        data_path, Path(manifest_path), preview_path, preview_video_path, audio_cache_path,
        source_working_path, source_preview_path,
    ):
        try:
            total += p.stat().st_size
        except OSError:
            pass
    for cache_dir in (data_path.with_suffix(".final.video"), data_path.with_suffix(".fl2va.video")):
        if cache_dir.exists():
            for child in cache_dir.iterdir():
                try:
                    if child.is_file():
                        total += child.stat().st_size
                except OSError:
                    pass
    return float(total / (1024.0 * 1024.0))


def _write_tensor_raw(file_obj, tensor):
    """Write one contiguous tensor without a giant serialization bytes object."""
    x = tensor.detach()
    if x.device.type != "cpu":
        x = x.to(device="cpu")
    if not x.is_contiguous():
        x = x.contiguous()

    offset = int(file_obj.tell())
    shape = [int(v) for v in x.shape]
    dtype_name = _dtype_name(x)
    nbytes = int(x.numel() * x.element_size())

    # Viewing as uint8 makes numpy() work for BF16/FP8 too; memoryview avoids
    # another full-size bytes copy in Python.
    raw = x.view(torch.uint8).numpy()
    written = int(file_obj.write(memoryview(raw)))
    if written != nbytes:
        raise IOError(f"H3 Disk Cache short write: {written}/{nbytes} bytes.")

    return {
        "offset": offset,
        "nbytes": nbytes,
        "shape": shape,
        "dtype": dtype_name,
    }


def _map_tensor(data_path, spec):
    """Memory-map one tensor. Pages are faulted in only when actually touched."""
    data_path = Path(data_path)
    offset = int(spec["offset"])
    nbytes = int(spec["nbytes"])
    shape = tuple(int(v) for v in spec["shape"])
    dtype = _dtype_from_name(spec["dtype"])

    if nbytes <= 0:
        raise ValueError("H3 Disk Cache: invalid zero-sized tensor.")
    mm = np.memmap(
        str(data_path), mode="c", dtype=np.uint8, offset=offset, shape=(nbytes,)
    )
    raw = torch.from_numpy(mm)
    tensor = raw.view(dtype).reshape(shape)
    return tensor


def _load_segment_video(data_path, desc):
    video = _map_tensor(data_path, desc["video"])
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if video.ndim != 5 or int(video.shape[0]) != 1:
        raise ValueError(f"Invalid cached H3 video shape: {tuple(video.shape)}")
    return video


def _load_segment_audio(data_path, desc):
    audio = _map_tensor(data_path, desc["audio"])
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    if audio.ndim != 4 or int(audio.shape[0]) != 1:
        raise ValueError(f"Invalid cached H3 audio shape: {tuple(audio.shape)}")
    return audio


def _append_segment(data_path, latent, index, trim_frames, validated, manifest):
    video, audio = _streams_from_latent(latent, "samples")
    _validate_batch_one(video, audio)
    if manifest.get("geometry") is not None:
        _validate_geometry(manifest, video, audio)

    trim = int(trim_frames)
    frames = _frames_from_video_t(int(video.shape[2]))
    if index == 0:
        trim = 0
    else:
        if trim < 0:
            raise ValueError("MiniMax H3 Disk Join: trim_frames cannot be negative.")
        if trim > 0 and _steps_for_frames(trim) is None:
            raise ValueError(
                f"MiniMax H3 Disk Join: trim_frames={trim} is not on H3 grid."
            )
        if trim >= frames:
            raise ValueError("MiniMax H3 Disk Join: trim removes the entire clip.")

    _ensure_data_file(data_path)
    with open(data_path, "ab", buffering=0) as f:
        video_spec = _write_tensor_raw(f, video)
        audio_spec = _write_tensor_raw(f, audio)
        segment_end = int(f.tell())
        f.flush()
        os.fsync(f.fileno())

    return {
        "index": int(index),
        "validated": bool(validated),
        "frames": int(frames),
        "trim_frames": int(trim),
        "video": video_spec,
        "audio": audio_spec,
        "segment_end": segment_end,
    }, _geometry(video, audio)


def _truncate_chain(data_path, manifest_path, manifest, index):
    """
    Keep clips [0:index), discard index and everything after it.
    Manifest prefix is committed first, so an interruption can only roll back.
    """
    index = max(0, int(index))
    old = [dict(x) for x in manifest.get("segments", [])]
    prefix = old[:index]
    truncate_at = _DATA_START if not prefix else _segment_end(prefix[-1])

    reduced = dict(manifest)
    reduced["segments"] = prefix
    if index == 0:
        reduced["geometry"] = None
    reduced["final_frame_count"] = _final_frame_count(prefix)
    # The assembled preview is derived from the old timeline. A rerun may keep
    # every decoded checkpoint before ``index``, but the joined preview itself
    # must never survive the edit or Final Decode could publish stale pixels.
    for key in (
        "preview_committed_count",
        "preview_audio_mode",
        "preview_fl2va_timeline_signature",
        "preview_updated_at",
        "preview_portable_full",
    ):
        reduced.pop(key, None)
    for preview_file in (
        _decoded_preview_cache_path(data_path),
        _decoded_preview_video_cache_path(data_path),
    ):
        try:
            Path(preview_file).unlink(missing_ok=True)
        except OSError:
            pass
    # Exact Ref2VA final sidecars are independent files. Drop only the suffix
    # whose latent descriptors were truncated; retained clips keep their final
    # bitstreams untouched.
    final_dir = Path(data_path).with_suffix(".final.video")
    if final_dir.exists():
        for sidecar in final_dir.glob("ref2va_*.*"):
            match = re.match(r"ref2va_(\d+)\.", sidecar.name)
            if match and int(match.group(1)) >= int(index):
                try:
                    sidecar.unlink(missing_ok=True)
                except OSError:
                    pass

    reduced["updated_at"] = time.time()
    _write_json_atomic(manifest_path, reduced)

    _ensure_data_file(data_path)
    with open(data_path, "r+b") as f:
        f.truncate(truncate_at)
        f.flush()
        os.fsync(f.fileno())

    # The decoded PCM cache follows the same retained clip prefix. Full-batch
    # and clip-by-clip therefore keep exactly the audio cache that belongs to
    # the surviving segments, with no recovery/redecode path.
    _truncate_decoded_audio_cache(data_path, prefix)
    return reduced


class _LazyDiskLatent(dict):
    """Small LATENT-compatible proxy; tensors stay mmap-backed until consumed."""

    def __init__(self, data_path, desc):
        super().__init__()
        self.data_path = str(data_path)
        self.desc = dict(desc)

    def _samples(self):
        video = _load_segment_video(self.data_path, self.desc)
        audio = _load_segment_audio(self.data_path, self.desc)
        return comfy.nested_tensor.NestedTensor((video, audio))

    def get(self, key, default=None):
        if key == "samples":
            return self._samples()
        if key in ("noise_mask", "batch_index"):
            return default
        return default

    def __getitem__(self, key):
        if key == "samples":
            return self._samples()
        raise KeyError(key)

    def __contains__(self, key):
        return key == "samples"

    def keys(self):
        return ("samples",)

    def copy(self):
        # Compatibility with nodes that copy LATENT dictionaries.
        return {"samples": self._samples()}


def _proxy_at(data_path, manifest, index):
    segments = manifest.get("segments", [])
    index = int(index)
    if index < 0 or index >= len(segments):
        raise ValueError(
            f"MiniMax H3 Disk Join: cached clip {index + 1} is unavailable."
        )
    return _LazyDiskLatent(data_path, segments[index])


def _last_proxy(data_path, manifest):
    segments = manifest.get("segments", [])
    if not segments:
        raise ValueError("MiniMax H3 Disk Join: cache contains no clip.")
    return _proxy_at(data_path, manifest, len(segments) - 1)


def _manifest_for_first(owner_id, fps):
    data_path, manifest_path = _chain_paths(owner_id)
    manifest = _load_manifest_from_paths(data_path, manifest_path)
    if manifest is None:
        _new_data_file(data_path)
        _new_audio_cache_file(_decoded_audio_cache_path(data_path))
        manifest = {
            "version": CACHE_VERSION,
            "build": BUILD,
            "owner_id": str(owner_id),
            "fps": float(fps),
            "geometry": None,
            "segments": [],
            "final_frame_count": 0,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        _write_json_atomic(manifest_path, manifest)
    return data_path, manifest_path, manifest


def _effective_state(previous_cache, run_mode, fps, unique_id):
    if previous_cache is not None:
        data_path, manifest_path, manifest = _load_manifest(previous_cache)
        mode = str(previous_cache.get("run_mode", run_mode))
        stop = bool(previous_cache.get("stop", False))
        index = int(previous_cache.get("next_index", len(manifest.get("segments", []))))
    else:
        owner = unique_id if unique_id is not None else "first_join"
        data_path, manifest_path, manifest = _manifest_for_first(owner, fps)
        mode = str(run_mode)
        stop = False
        index = 0

    if mode not in ("full_batch", "clip_by_clip"):
        mode = "full_batch"
    if abs(float(manifest.get("fps", fps)) - float(fps)) > 1e-6:
        raise ValueError(
            f"MiniMax H3 Disk Join: chain fps={manifest.get('fps')} but node fps={fps}."
        )
    return data_path, manifest_path, manifest, mode, stop, index


class MiniMaxH3MotionContextDiskJoin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"lazy": True}),
                "validated": ("BOOLEAN", {"default": False}),
                "run_mode": (
                    ["full_batch", "clip_by_clip"],
                    {"default": "full_batch"},
                ),
                "fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
            },
            "optional": {
                "previous_cache": (CACHE_TYPE,),
                "trim_frames": ("INT", {"forceInput": True, "lazy": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (CACHE_TYPE, "LATENT", "INT", "INT", "STRING", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = (
        "cache",
        "cached_samples",
        "clip_count",
        "frame_count",
        "status",
        "cache_size_mb",
        "cache_path",
        "build",
    )
    FUNCTION = "join"
    CATEGORY = "MiniMax H3"

    def check_lazy_status(
        self,
        samples=None,
        trim_frames=None,
        validated=False,
        run_mode="full_batch",
        fps=24.0,
        previous_cache=None,
        unique_id=None,
    ):
        try:
            data_path, manifest_path, manifest, mode, stop, index = _effective_state(
                previous_cache, run_mode, fps, unique_id
            )
        except Exception:
            # Let execute surface the real error; request the minimum normal path.
            needed = []
            if samples is None:
                needed.append("samples")
            if previous_cache is not None and trim_frames is None:
                needed.append("trim_frames")
            return needed

        # In clip-by-clip mode, once the first candidate has been generated,
        # every later Disk Join becomes a metadata-only pass-through. Its
        # sampler/RAM branch is therefore never requested in this execution.
        if mode == "clip_by_clip" and stop:
            return []

        segments = manifest.get("segments", [])
        existing = index < len(segments)

        # A validated cached clip is immutable and needs no sampler branch.
        if bool(validated) and existing:
            return []

        needed = []
        if samples is None:
            needed.append("samples")
        if index > 0 and trim_frames is None:
            needed.append("trim_frames")
        return needed

    def join(
        self,
        samples=None,
        trim_frames=None,
        validated=False,
        run_mode="full_batch",
        fps=24.0,
        previous_cache=None,
        unique_id=None,
        reuse_existing=False,
        computed=False,
        generation_seed=None,
        generation_clip_id=None,
        first_visible_offset=0,
    ):
        data_path, manifest_path, manifest, mode, stop, index = _effective_state(
            previous_cache, run_mode, fps, unique_id
        )
        segments = [dict(x) for x in manifest.get("segments", [])]

        # Downstream of the first unvalidated clip in incremental mode:
        # preserve the same cache handle and do not touch any sampler input.
        if mode == "clip_by_clip" and stop:
            status = f"skipped after clip {len(segments)} (clip_by_clip)"
            handle = _make_handle(
                data_path, manifest_path, manifest, mode, stop=True, status=status,
                previous_cache=previous_cache,
            )
            size = _cache_size_mb(data_path, manifest_path)
            return (
                handle,
                _last_proxy(data_path, manifest),
                len(segments),
                int(manifest.get("final_frame_count", 0)),
                status,
                size,
                str(data_path.parent),
                BUILD,
            )

        if index < 0 or index > len(segments):
            raise RuntimeError(
                f"MiniMax H3 Disk Join: invalid chain index {index}/{len(segments)}."
            )

        existing = index < len(segments)

        if bool(validated) and index > 0:
            if not all(bool(x.get("validated", False)) for x in segments[:index]):
                raise ValueError(
                    f"MiniMax H3 Disk Join: clip {index + 1} cannot be validated "
                    "before every previous clip is validated."
                )

        if bool(reuse_existing) and existing:
            # Full-batch resume checkpoint: advance through an already computed
            # unvalidated clip without touching its latent bytes or validation
            # state. This is deliberately an internal Extender path; the public
            # Disk Join node keeps its historical inputs unchanged.
            status = f"clip {index + 1} resumed from checkpoint"

        elif bool(validated) and existing:
            # Commit/freeze the existing candidate without evaluating samples.
            if not bool(segments[index].get("validated", False)) or bool(segments[index].get("computed", False)):
                segments[index]["validated"] = True
                segments[index].pop("computed", None)
                manifest = dict(manifest)
                manifest["segments"] = segments
                manifest["build"] = BUILD
                manifest["updated_at"] = time.time()
                _write_json_atomic(manifest_path, manifest)
                status = f"clip {index + 1} validated from disk"
            else:
                status = f"clip {index + 1} validated (disk)"

        else:
            # OFF means candidate: every active execution rewrites this clip and
            # invalidates/truncates the entire downstream tail in one operation.
            if samples is None:
                raise RuntimeError("MiniMax H3 Disk Join: active clip needs samples.")
            trim = 0 if index == 0 else int(trim_frames if trim_frames is not None else 22)

            if existing or len(segments) > index:
                manifest = _truncate_chain(data_path, manifest_path, manifest, index)
                segments = [dict(x) for x in manifest.get("segments", [])]

            desc, geom = _append_segment(
                data_path,
                samples,
                index=index,
                trim_frames=trim,
                validated=bool(validated),
                manifest=manifest,
            )
            if index == 0 and int(first_visible_offset or 0) > 0:
                visible_offset = int(first_visible_offset)
                source_frames = int(desc.get("frames", 0) or 0)
                if visible_offset < 0 or visible_offset >= source_frames:
                    raise ValueError(
                        "MiniMax H3 Disk Join: invalid Clip 0 continuation visible offset "
                        f"{visible_offset}/{source_frames}."
                    )
                desc["source_frames"] = int(source_frames)
                desc["visible_offset"] = int(visible_offset)
                desc["frames"] = int(source_frames - visible_offset)
                desc["continued_from_source"] = True
            if generation_seed is not None:
                desc["generation_seed"] = int(generation_seed)
            if generation_clip_id is not None:
                desc["clip_id"] = str(generation_clip_id)
            if bool(computed) and not bool(validated):
                desc["computed"] = True
            segments = [dict(x) for x in manifest.get("segments", [])] + [desc]
            manifest = dict(manifest)
            manifest["geometry"] = geom if manifest.get("geometry") is None else manifest["geometry"]
            manifest["segments"] = segments
            manifest["final_frame_count"] = _final_frame_count(segments)
            manifest["build"] = BUILD
            manifest["updated_at"] = time.time()
            _write_json_atomic(manifest_path, manifest)
            status = (
                f"clip {index + 1} validated + cached"
                if bool(validated)
                else f"clip {index + 1} candidate cached"
            )

        # The first OFF clip terminates only the current incremental execution.
        stop_out = bool(mode == "clip_by_clip" and not bool(validated))
        handle = _make_handle(
            data_path, manifest_path, manifest, mode, stop=stop_out, status=status,
            next_index=index + 1, previous_cache=previous_cache,
        )
        size = _cache_size_mb(data_path, manifest_path)

        _LOG.info(
            "H3 Disk Join: mode=%s clip=%d validated=%s stop=%s clips=%d frames=%d cache=%.1f MB",
            mode,
            index + 1,
            bool(validated),
            stop_out,
            len(manifest.get("segments", [])),
            int(manifest.get("final_frame_count", 0)),
            size,
        )

        return (
            handle,
            _proxy_at(data_path, manifest, index),
            len(manifest.get("segments", [])),
            int(manifest.get("final_frame_count", 0)),
            status,
            size,
            str(data_path.parent),
            BUILD,
        )


# -----------------------------------------------------------------------------
# Final streaming decode - minimum RAM path: one seam pair at a time.
# -----------------------------------------------------------------------------


def _build_pair_video(data_path, prev_desc, curr_desc):
    prev_v = _load_segment_video(data_path, prev_desc)
    next_v = _load_segment_video(data_path, curr_desc)

    if tuple(prev_v.shape[:2]) != tuple(next_v.shape[:2]) or tuple(prev_v.shape[3:]) != tuple(next_v.shape[3:]):
        raise ValueError("Disk Final Decode: video latent geometry mismatch.")

    previous_frames = _frames_from_video_t(int(prev_v.shape[2]))
    next_frames = _frames_from_video_t(int(next_v.shape[2]))
    trim = int(curr_desc["trim_frames"])
    video_trim_t = 0 if trim == 0 else _steps_for_frames(trim)
    if trim > 0 and video_trim_t is None:
        raise ValueError(f"Disk Final Decode: trim_frames={trim} is not on H3 grid.")
    if int(video_trim_t) >= int(next_v.shape[2]):
        raise ValueError("Disk Final Decode: trim removes entire continuation.")

    warmup_video_t = 5 if int(video_trim_t) >= 7 else 0
    decode_start_t = int(video_trim_t) - int(warmup_video_t)
    warmup_start_frames = _pixel_frames(decode_start_t) if decode_start_t > 0 else 0
    warmup_frames = trim - warmup_start_frames
    if warmup_frames < 0:
        raise RuntimeError("Disk Final Decode: negative VAE warm-up.")

    if (int(prev_v.shape[2]) - decode_start_t) % 5 != 0:
        raise RuntimeError("Disk Final Decode: H3 temporal phase mismatch.")

    chain = torch.cat((prev_v, next_v[:, :, decode_start_t:, :, :]), dim=2)
    decode_frames = _frames_from_video_t(int(chain.shape[2]))
    expected = previous_frames + next_frames - warmup_start_frames
    if decode_frames != expected:
        raise RuntimeError(
            f"Disk Final Decode: pair decode frames {decode_frames} != {expected}."
        )

    meta = {
        "previous_frames": int(previous_frames),
        "next_frames": int(next_frames),
        "trim_frames": int(trim),
        "warmup_frames": int(warmup_frames),
        "continued_frames": int(next_frames - trim),
        "decode_frames": int(decode_frames),
    }
    return chain, meta


def _decode_pair_video(vae, chain, meta):
    decoded = vae.decode(chain)
    if decoded.ndim == 5:
        decoded = decoded.reshape(
            -1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1]
        )
    if int(decoded.shape[0]) != int(meta["decode_frames"]):
        raise RuntimeError(
            f"Disk Final Decode: VAE returned {decoded.shape[0]}, "
            f"expected {meta['decode_frames']}."
        )

    prev_frames = int(meta["previous_frames"])
    warmup = int(meta["warmup_frames"])
    shift = _auto_early_seam_shift(
        decoded,
        previous_frames=prev_frames,
        warmup_frames=warmup,
        max_early=2,
    )
    start = prev_frames + warmup + int(shift)
    end = start + int(meta["continued_frames"])
    if start < 0 or end > int(decoded.shape[0]):
        raise RuntimeError("Disk Final Decode: seam crop lies outside decoded pair.")

    previous_raw = decoded[:prev_frames]
    current_raw = decoded[start:end]
    return decoded, previous_raw, current_raw, int(shift)


def _correct_isolated_bright_first_frame(previous_raw, current_raw):
    """Fix a bright/over-contrasted first frame on an otherwise good seam.

    Called ONLY if the existing 4-frame seam test accepts the pair. If the
    original correction runs, this helper is never called: no double grading.
    Only current_raw[0] is ever written; all other frames remain untouched.
    """
    current_n = int(current_raw.shape[0])
    if current_n < 3 or int(previous_raw.shape[0]) < 1:
        return current_raw

    # Preserve the existing isolated-bright-frame detection and thresholds.
    # The neighbors must agree, and the FIRST frame must be a positive spike.
    prev_ref = previous_raw[-min(4, int(previous_raw.shape[0])):]
    next_ref = current_raw[1:min(4, current_n)]
    prev_mean, prev_std, _ = _luma_stats(prev_ref)
    next_mean, next_std, _ = _luma_stats(next_ref)
    if abs(prev_mean - next_mean) >= 0.012:
        return current_raw

    first_mean, first_std, _ = _luma_stats(current_raw[:1])
    if first_mean - max(prev_mean, next_mean) <= 0.012:
        return current_raw

    target_mean = (prev_mean + next_mean) * 0.5
    offset = max(-0.060, min(0.0, target_mean - first_mean))

    # Match a contrast spike without touching well-matched contrast. Never
    # amplify contrast: this is a narrowly scoped flash-reduction guard.
    contrast_gain = 1.0
    if first_std > max(prev_std, next_std) + 0.0035:
        target_std = (prev_std + next_std) * 0.5
        contrast_gain = max(0.90, min(1.0, target_std / max(first_std, 1e-5)))

    def mean_saturation(frames):
        # Mean chroma magnitude (BT.601 Cb/Cr), measured one frame at a time to
        # avoid a full-clip float32 GPU allocation. HSV saturation rises when a dark
        # frame is darkened, which made this guard strip colour from dark scenes.
        total = 0.0
        count = int(frames.shape[0])
        for i in range(count):
            rgb_frame = frames[i, ..., :3].float()
            y = _luma_map(rgb_frame)
            cb = (rgb_frame[..., 2] - y) * 0.564
            cr = (rgb_frame[..., 0] - y) * 0.713
            total += float(torch.sqrt(cb * cb + cr * cr).mean().item())
            del rgb_frame, y, cb, cr
        return total / max(1, count)

    frame = current_raw[0]
    rgb = frame[..., :3].float()
    y = _luma_map(rgb)
    # Build the adjusted first frame in memory, before a SINGLE write below.
    # Brightness uses the existing capped offset; contrast operates on luma.
    matched_y = ((y - first_mean) * contrast_gain + first_mean + offset).clamp(0.0, 1.0)
    chroma = rgb - y.unsqueeze(-1)

    # IMPORTANT: measure saturation AFTER the brightness correction. A first
    # frame may start less saturated than its neighbors yet become *more*
    # saturated after the darkening offset (especially in shadow areas).
    # Measuring the uncorrected input would miss precisely that residual flash.
    prev_sat = mean_saturation(prev_ref)
    next_sat = mean_saturation(next_ref)
    candidate = (matched_y.unsqueeze(-1) + chroma).clamp(0.0, 1.0)
    candidate_sat = mean_saturation(candidate.unsqueeze(0))
    del candidate
    saturation_gain = 1.0
    # +3 %: the former +0.008 on HSV saturation (~0.25), as a ratio on chroma magnitude.
    if candidate_sat > max(prev_sat, next_sat) * 1.03:
        target_sat = (prev_sat + next_sat) * 0.5
        # A bounded scalar chroma adjustment preserves hue. Four tiny trials
        # on this *one* frame let us match the target after RGB clipping;
        # the original frame is never written or graded twice.
        low, high = 0.80, 1.0
        for _ in range(4):
            trial_gain = (low + high) * 0.5
            trial = (matched_y.unsqueeze(-1) + chroma * trial_gain).clamp(0.0, 1.0)
            trial_sat = mean_saturation(trial.unsqueeze(0))
            del trial
            if trial_sat > target_sat:
                high = trial_gain
            else:
                low = trial_gain
        saturation_gain = (low + high) * 0.5

    frame[..., :3] = (
        matched_y.unsqueeze(-1) + chroma * saturation_gain
    ).clamp(0.0, 1.0).to(frame.dtype)
    _LOG.info(
        "H3 Final Decode: isolated bright first seam frame corrected "
        "(before=%.4f, prev=%.4f, next=%.4f, offset=%.4f, "
        "contrast=%.4f, saturation_gain=%.4f)",
        first_mean, prev_mean, next_mean, offset, contrast_gain, saturation_gain,
    )
    return current_raw


def _correct_current_segment(previous_raw, current_raw, chunk_frames=8):
    """Memory-bounded disk Final Decode seam correction.

    This is mathematically equivalent to the disk path's former full-buffer
    photometric correction, but deliberately avoids allocating a second full
    RGB clip.

    ``current_raw`` is a disposable view into the decoded seam-pair buffer, so
    the correction is applied in place.  Large per-frame operations are then
    evaluated in small chunks to keep temporary float32 tensors bounded.  The
    RAM/legacy Join still uses its original helper unchanged.
    """
    tail_n = min(4, int(previous_raw.shape[0]))
    current_n = int(current_raw.shape[0])
    if tail_n < 1 or current_n < 1:
        return current_raw

    ref = previous_raw[-min(4, tail_n):]
    src = current_raw[:min(4, current_n)]

    ref_mean, ref_std, ref_med = _luma_stats(ref)
    src_mean, src_std, src_med = _luma_stats(src)

    if abs(ref_mean - src_mean) < 0.008 and abs(ref_med - src_med) < 0.012:
        # The normal correction is skipped, but a single bright first frame
        # can be hidden by the four-frame averages. Correct that one frame
        # only in this branch; never apply this on top of the normal seam fix.
        return _correct_isolated_bright_first_frame(previous_raw, current_raw)

    eps = 1e-4
    src_med_c = min(max(src_med, 0.05), 0.95)
    ref_med_c = min(max(ref_med, 0.05), 0.95)

    gamma_full = math.log(ref_med_c) / math.log(src_med_c)
    gamma_full = float(max(0.88, min(1.15, gamma_full)))

    src_y = _luma_map(src).detach().float()
    src_y_gamma = src_y.clamp(eps, 1.0).pow(gamma_full)
    gamma_mean = float(src_y_gamma.mean().item())
    if gamma_mean <= eps:
        del src_y, src_y_gamma
        return current_raw

    gain_full = ref_mean / gamma_mean
    gain_full = float(max(0.88, min(1.12, gain_full)))

    corrected_std = float(
        (src_y_gamma * gain_full).std(unbiased=False).clamp_min(1e-5).item()
    )
    contrast_full = ref_std / corrected_std if corrected_std > eps else 1.0
    contrast_full = float(max(0.92, min(1.08, contrast_full)))
    del src_y, src_y_gamma

    global_strength = 0.55
    seam_full_mean = gamma_mean * gain_full
    mean_offset = ref_mean - seam_full_mean
    step = max(1, int(chunk_frames))

    # Global correction, in place, with bounded temporary tensors.
    for start in range(0, current_n, step):
        end = min(current_n, start + step)
        segment = current_raw[start:end]
        rgb = segment[..., :3].float()
        y = _luma_map(rgb)
        y_full = y.clamp(eps, 1.0).pow(gamma_full)
        y_full = (y_full - ref_mean) * contrast_full + ref_mean
        y_full = y_full * gain_full
        y_full = (y_full + mean_offset).clamp(0.0, 1.0)
        delta = (y_full - y) * global_strength
        segment[..., :3] = (
            rgb + delta.unsqueeze(-1)
        ).clamp(0.0, 1.0).to(segment.dtype)
        del segment, rgb, y, y_full, delta

    # Same local first-three-frame stabilization as the legacy helper.
    local_count = min(3, current_n)
    if local_count > 0:
        stable_start = min(current_n, local_count)
        stable_end = min(current_n, stable_start + 4)
        if stable_end > stable_start:
            stable_mean, _, _ = _luma_stats(current_raw[stable_start:stable_end])
        else:
            stable_mean = ref_mean

        local_mix = (0.10, 0.40, 0.75)
        for j in range(local_count):
            frame = current_raw[j]
            rgb = frame[..., :3].float()
            y = _luma_map(rgb)
            current_mean = float(y.mean().item())
            t = local_mix[j]
            target_mean = ref_mean * (1.0 - t) + stable_mean * t
            offset = max(-0.060, min(0.060, float(target_mean - current_mean)))
            y_local = (y + offset).clamp(0.0, 1.0)
            delta = y_local - y
            frame[..., :3] = (
                rgb + delta.unsqueeze(-1)
            ).clamp(0.0, 1.0).to(frame.dtype)
            del frame, rgb, y, y_local, delta

    # Same +3.5% stable continuation lift, also chunked in place.
    tail_gain = 1.035
    tail_start = 3
    if tail_start < current_n:
        for start in range(tail_start, current_n, step):
            end = min(current_n, start + step)
            tail = current_raw[start:end]
            rgb = tail[..., :3].float()
            y = _luma_map(rgb)
            y_lift = (y * tail_gain).clamp(0.0, 1.0)

            count = int(tail.shape[0])
            strength = torch.ones(
                (count, 1, 1), device=y.device, dtype=y.dtype
            )
            offset0 = start - tail_start
            if offset0 == 0 and count >= 1:
                strength[0] = 1.0 / 3.0
            if offset0 <= 1 < offset0 + count:
                strength[1 - offset0] = 2.0 / 3.0

            delta = (y_lift - y) * strength
            tail[..., :3] = (
                rgb + delta.unsqueeze(-1)
            ).clamp(0.0, 1.0).to(tail.dtype)
            del tail, rgb, y, y_lift, strength, delta

    return current_raw


def _flatten_seam_transient(previous_raw, current_raw, span=12, settle=4):
    """Remove a bright, contrasty, saturated transient that decays over the first frames.

    H3 sampling can start a continuation brighter, more contrasted and
    more saturated than the previous clip, then settle back over about ten
    frames. The seam correction above stabilizes the first three frames only, so
    the rest of that decay shows as a flash. After it ran, draw for each measure
    (mean luma, luma contrast, saturation) a straight line from the previous
    clip's end level to the continuation's settled level (frames ``span`` to
    ``span + settle``), and bring every frame of that stretch that sits above a
    line back onto it. Frames are only ever darkened (by at most 0.06 luma) and
    flattened (contrast gain >= 0.85); their colour is brought onto the line either
    way (chroma gain 0.75 to 1.25). Saturation is measured as the mean chroma
    magnitude, which brightness changes leave alone. A continuation too short to
    show its settled level is left as it is.
    """
    current_n = int(current_raw.shape[0])
    if int(previous_raw.shape[0]) < 1 or current_n < span + settle:
        return current_raw

    def saturation(rgb):
        # Mean chroma magnitude (BT.601 Cb/Cr). Unlike HSV saturation it does not
        # change with brightness, and it scales exactly with a chroma gain.
        y = _luma_map(rgb).unsqueeze(-1)
        cb = (rgb[..., 2:3] - y) * 0.564
        cr = (rgb[..., 0:1] - y) * 0.713
        return float(torch.sqrt(cb * cb + cr * cr).mean().item())

    def measures(frames):
        values = []
        for i in range(int(frames.shape[0])):
            rgb = frames[i, ..., :3].float()
            y = _luma_map(rgb)
            values.append((float(y.mean().item()), float(y.std(unbiased=False).item()), saturation(rgb)))
            del rgb, y
        return [sum(v[j] for v in values) / len(values) for j in range(3)]

    # Reference: where the previous clip is heading at the seam. Its last four frames
    # give the level (centred 2.5 frames before the seam); a straight fit over its last
    # eight frames gives the trend, so a scene that darkens or brightens is followed
    # instead of lagging behind (bounded to +/-0.02 luma, +/-15 % for the others).
    previous_n = int(previous_raw.shape[0])
    ref = measures(previous_raw[-min(4, previous_n):])
    if previous_n >= 8:
        history = [measures(previous_raw[i:i + 1]) for i in range(previous_n - 8, previous_n)]
        x = [i - 3.5 for i in range(8)]
        for j in range(3):
            slope = sum(xi * h[j] for xi, h in zip(x, history)) / sum(xi * xi for xi in x)
            limit = 0.02 if j == 0 else 0.15 * abs(ref[j])
            ref[j] += max(-limit, min(limit, slope * 2.5))
    settled = measures(current_raw[span:span + settle])
    changed = []
    lowering = False
    for k in range(span):
        target_mean, target_std, target_sat = (r + (s - r) * (k / span) for r, s in zip(ref, settled))
        frame = current_raw[k]
        rgb = frame[..., :3].float()
        y = _luma_map(rgb)
        mean = float(y.mean().item())
        std = float(y.std(unbiased=False).item())
        # Start lowering above ~1/255 over the line (no single-frame dip on a near
        # match); once started, keep following the line while frames sit above it.
        excess = mean - target_mean
        lowering = excess > 0.004 or (lowering and excess > 0.0)
        offset = -min(excess, 0.060) if lowering else 0.0
        gain = max(0.85, target_std / std) if std > target_std * 1.005 and std > 1e-5 else 1.0
        new_y = ((y - mean) * gain + mean + offset).clamp(0.0, 1.0)
        chroma = rgb - y.unsqueeze(-1)
        candidate = (new_y.unsqueeze(-1) + chroma).clamp(0.0, 1.0)
        chroma_gain = 1.0
        candidate_sat = saturation(candidate)
        if candidate_sat > target_sat * 1.005 or candidate_sat < target_sat * 0.995:
            # Scalar chroma gain onto the line, either way (a continuation can also start
            # washed out): keeps the hue, and the chroma magnitude follows it exactly.
            chroma_gain = max(0.75, min(1.25, target_sat / max(candidate_sat, 1e-5)))
            candidate = (new_y.unsqueeze(-1) + chroma * chroma_gain).clamp(0.0, 1.0)
        if offset or gain != 1.0 or chroma_gain != 1.0:
            frame[..., :3] = candidate.to(frame.dtype)
            changed.append(f"{k}:{offset:+.4f}/x{gain:.3f}/s{chroma_gain:.3f}")
        del frame, rgb, y, new_y, chroma, candidate
    if changed:
        _LOG.info("H3 Final Decode: seam transient flattened (prev=%s, settled=%s, frames %s)",
                  "/".join("%.4f" % v for v in ref), "/".join("%.4f" % v for v in settled), " ".join(changed))
    return current_raw


def _find_ffmpeg():
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return str(exe)
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError("MiniMax H3 Disk Final Decode: ffmpeg executable not found.")


_NVENC_H264_CACHE = {}


def _h264_nvenc_available(ffmpeg):
    """Return True only when this ffmpeg can actually start an NVENC H.264 encode.

    Checking the encoder list is not enough: ffmpeg may have been compiled with
    h264_nvenc while the NVIDIA driver/GPU encoder is unavailable. A tiny 256x256
    one-frame probe catches both cases while staying above NVENC minimum
    H.264 dimensions on recent NVIDIA GPUs. The result is cached per ffmpeg binary.
    """
    key = str(Path(ffmpeg).resolve()) if ffmpeg else str(ffmpeg)
    cached = _NVENC_H264_CACHE.get(key)
    if cached is not None:
        return bool(cached)

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=256x256:r=1",
        "-frames:v", "1", "-an",
        "-c:v", "h264_nvenc",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8
        )
        available = proc.returncode == 0
    except Exception:
        available = False

    _NVENC_H264_CACHE[key] = bool(available)
    if available:
        _LOG.info("H3 Final Decode: H.264 NVENC available; using hardware encoder by default.")
    else:
        _LOG.info("H3 Final Decode: H.264 NVENC unavailable; falling back to libx264 CPU.")
    return bool(available)


def _preferred_h264_ffmpeg(ffmpeg):
    """Prefer a working NVENC-capable ffmpeg only for automatic H.264.

    imageio-ffmpeg remains the default binary for every other codec/path. If its
    bundled ffmpeg lacks NVENC, a system ffmpeg is tried as a hardware-only
    alternative without changing HEVC, FFV1, muxing, or metadata behavior.
    """
    if _h264_nvenc_available(ffmpeg):
        return ffmpeg
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        try:
            same = Path(system_ffmpeg).resolve() == Path(ffmpeg).resolve()
        except Exception:
            same = str(system_ffmpeg) == str(ffmpeg)
        if not same and _h264_nvenc_available(system_ffmpeg):
            return str(system_ffmpeg)
    return ffmpeg


def _nvenc_preset_from_x264(preset):
    # Preserve the existing speed intent while mapping x264 names to NVENC's p1-p7.
    return {
        "ultrafast": "p1",
        "superfast": "p2",
        "veryfast": "p3",
        "faster": "p4",
        "fast": "p4",
        "medium": "p5",
        "slow": "p6",
    }.get(str(preset), "p4")


def _h264_encode_args(ffmpeg, crf, preset, *, force_cpu=False):
    if not force_cpu and _h264_nvenc_available(ffmpeg):
        return [
            "-c:v", "h264_nvenc",
            "-preset", _nvenc_preset_from_x264(preset),
            "-tune", "hq",
            "-rc", "vbr",
            "-cq", str(int(crf)),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ]
    return [
        "-c:v", "libx264",
        "-preset", str(preset),
        "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p",
    ]


def _resolve_final_output_directory(output_directory):
    """Resolve Final Decode exports inside ComfyUI's configured output root."""
    root = (Path(folder_paths.get_output_directory()) if folder_paths is not None
            else Path.cwd() / "output").resolve()
    value = str(output_directory or "").strip()
    requested = Path(value).expanduser() if value else Path(".")
    out_dir = (root / requested).resolve()
    if not out_dir.is_relative_to(root):
        raise ValueError("Disk Final Decode: output_directory must stay inside ComfyUI's output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _next_output_path(output_dir, prefix, extension):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_safe_name(prefix)}_{time.strftime('%Y%m%d_%H%M%S')}"
    first = output_dir / f"{stem}.{extension}"
    if not first.exists():
        return first
    for i in range(1, 1000000):
        p = output_dir / f"{stem}_{i:05d}.{extension}"
        if not p.exists():
            return p
    raise RuntimeError("Disk Final Decode: could not allocate output filename.")


def _replace_output_from_preview(
    preview_path, output_dir, filename_prefix, ffmpeg=None, color_timeline=None, *, copy_only=False
):
    """Atomically save a new timestamped output from the current full preview.

    The rolling browser preview stays neutral/non-destructive. User color
    adjustments are baked only into the persistent autosave copy.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = _next_output_path(output_dir, filename_prefix, "mp4")
    tmp = output_dir / f".{destination.stem}.{uuid.uuid4().hex[:10]}.tmp.mp4"
    try:
        if ffmpeg is not None and _timeline_has_color(color_timeline):
            _apply_color_timeline_to_file(
                ffmpeg, preview_path, tmp, color_timeline,
                codec="H.264", crf=17, preset="fast",
            )
        else:
            # The neutral preview is already the exact file we want to persist.
            # Prefer a same-volume hardlink so long clip-by-clip previews are not
            # recopied in full after every card. Cross-volume/unsupported filesystems
            # transparently fall back to the previous copy2 behaviour.
            if copy_only:
                # FaceRefine must be able to atomically replace this output
                # even if a browser is still reading the neutral preview.
                shutil.copy2(Path(preview_path), tmp)
            else:
                try:
                    os.link(Path(preview_path), tmp)
                except OSError:
                    shutil.copy2(Path(preview_path), tmp)
        os.replace(tmp, destination)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return destination


def _start_video_encoder(
    ffmpeg, temp_video, width, height, fps, codec, crf, preset, log_path,
    video_filter=None,
):
    if str(codec) == "H.265 / HEVC":
        enc = ["-c:v", "libx265", "-preset", str(preset), "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]
    elif str(codec) == "FFV1 lossless":
        enc = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp"]
    else:
        force_cpu = str(codec) == "H.264 CPU (libx264)"
        if not force_cpu:
            ffmpeg = _preferred_h264_ffmpeg(ffmpeg)
        enc = _h264_encode_args(ffmpeg, crf, preset, force_cpu=force_cpu)

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s:v", f"{int(width)}x{int(height)}",
        "-r", f"{float(fps):.9f}",
        "-i", "pipe:0",
    ]
    if video_filter:
        cmd += ["-vf", str(video_filter)]
    cmd += [
        "-an",
        *enc,
        str(temp_video),
    ]
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_f
    )
    return proc, log_f


def _write_image_frames(proc, images, batch_frames=8):
    if proc.stdin is None:
        raise RuntimeError("Disk Final Decode: ffmpeg stdin is closed.")
    n = int(images.shape[0])
    for i in range(0, n, int(batch_frames)):
        part = images[i:i + int(batch_frames), ..., :3]
        part = (
            part.detach().float().clamp(0.0, 1.0)
            .mul(255.0).add_(0.5).to(torch.uint8)
            .cpu().contiguous()
        )
        # part is already contiguous uint8. Feed its buffer directly to ffmpeg
        # instead of materialising a second Python bytes object with .tobytes().
        proc.stdin.write(memoryview(part.numpy()).cast("B"))
        del part


def _finish_process(proc, log_f, log_path, label):
    if proc.stdin is not None and not proc.stdin.closed:
        proc.stdin.close()
    code = proc.wait()
    log_f.close()
    if code != 0:
        tail = ""
        try:
            tail = Path(log_path).read_bytes()[-12000:].decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(f"{label} failed with code {code}.\n{tail}")


def _decode_audio_latent(audio_vae, latent, frames, fps):
    waveform = audio_vae.decode(latent).movedim(-1, 1)
    std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    waveform = waveform / std
    sr = int(
        getattr(
            audio_vae,
            "audio_sample_rate_output",
            getattr(audio_vae, "audio_sample_rate", 32000),
        )
    )
    return _audio_exact_frames(
        {"waveform": waveform, "sample_rate": sr}, int(frames), float(fps)
    )


def _decode_single_audio(data_path, desc, audio_vae, fps):
    latent = _load_segment_audio(data_path, desc)
    source_frames = int(desc.get("source_frames", desc.get("frames", 0)) or 0)
    visible_frames = int(desc.get("frames", source_frames) or source_frames)
    visible_offset = int(desc.get("visible_offset", 0) or 0)
    if source_frames <= 0 or visible_frames <= 0 or visible_offset < 0:
        raise ValueError("H3 audio decode: invalid source/visible frame geometry.")
    if visible_offset + visible_frames > source_frames:
        raise ValueError(
            "H3 audio decode: visible window lies outside source latent "
            f"({visible_offset}+{visible_frames}>{source_frames})."
        )

    decoded = _decode_audio_latent(audio_vae, latent, source_frames, fps)
    if visible_offset == 0 and visible_frames == source_frames:
        return decoded

    sr = int(decoded["sample_rate"])
    start = int(round(float(visible_offset) / float(fps) * sr))
    count = int(round(float(visible_frames) / float(fps) * sr))
    wave = decoded["waveform"][..., start:start + count]
    visible = {"waveform": wave, "sample_rate": sr}
    return _audio_exact_frames(visible, visible_frames, fps)


def _decode_pair_audio(data_path, prev_desc, curr_desc, audio_vae, fps, seam_shift):
    prev_a = _load_segment_audio(data_path, prev_desc)
    next_a = _load_segment_audio(data_path, curr_desc)

    previous_frames = int(prev_desc.get("source_frames", prev_desc["frames"]))
    next_frames = int(curr_desc.get("source_frames", curr_desc["frames"]))
    trim = int(curr_desc["trim_frames"])
    video_trim_t = 0 if trim == 0 else _steps_for_frames(trim)
    if trim > 0 and video_trim_t is None:
        raise ValueError("Disk Final Decode audio: invalid H3 trim grid.")

    warmup_video_t = 5 if int(video_trim_t) >= 7 else 0
    decode_start_t = int(video_trim_t) - int(warmup_video_t)
    warmup_start_frames = _pixel_frames(decode_start_t) if decode_start_t > 0 else 0
    warmup_frames = trim - warmup_start_frames

    decode_frames = previous_frames + next_frames - warmup_start_frames
    target_audio_t = _audio_t_for_frames(decode_frames)
    audio_start_t = int(prev_a.shape[-1]) + int(next_a.shape[-1]) - int(target_audio_t)
    if audio_start_t < 0 or audio_start_t >= int(next_a.shape[-1]):
        raise RuntimeError("Disk Final Decode audio: invalid warm-up start.")

    chain_audio = torch.cat((prev_a, next_a[..., audio_start_t:]), dim=-1)
    decoded = _decode_audio_latent(audio_vae, chain_audio, decode_frames, fps)
    w = decoded["waveform"]
    sr = int(decoded["sample_rate"])

    prev_n = int(round(float(previous_frames) / float(fps) * sr))
    effective_warm = max(0, int(warmup_frames) + int(seam_shift))
    warm_n = int(round(float(effective_warm) / float(fps) * sr))
    cut_b = prev_n + warm_n
    if cut_b >= int(w.shape[-1]):
        raise RuntimeError("Disk Final Decode audio: warm-up removes continuation.")

    pair = {
        "waveform": torch.cat((w[..., :prev_n], w[..., cut_b:]), dim=-1),
        "sample_rate": sr,
    }
    final_frames = previous_frames + next_frames - trim
    pair = _audio_exact_frames(pair, final_frames, fps)
    return pair, previous_frames, next_frames - trim


def _smooth_segment_entry_level(
    previous_tail,
    current,
    sample_rate,
    level_milliseconds=10.0,
    ramp_milliseconds=300.0,
    max_atten_db=18.0,
):
    """Soften a local upward loudness step without moving the audio timeline.

    H3 can generate a genuinely different musical state for the continuation
    clip. That cannot be repaired by a splice operation, but a sudden onset
    right after a quiet clip tail is especially audible as a bump. Measure the
    *very end* of the accepted previous PCM (10 ms) and the beginning of the
    new clip, then attenuate only the new clip when needed and let it rise
    smoothly to its native level over 300 ms. We deliberately never boost a
    quiet continuation: this is a seam mask, not loudness mastering.
    """
    if previous_tail is None or int(previous_tail.shape[-1]) < 2 or int(current.shape[-1]) < 2:
        return current

    sr = max(1, int(sample_rate))
    level_n = int(round(float(level_milliseconds) * 0.001 * sr))
    level_n = max(2, min(level_n, int(previous_tail.shape[-1]), int(current.shape[-1])))
    ramp_n = int(round(float(ramp_milliseconds) * 0.001 * sr))
    ramp_n = max(2, min(ramp_n, int(current.shape[-1])))

    prev = previous_tail[..., -level_n:].detach().float()
    head = current[..., :level_n].detach().float()
    prev_level = float(torch.sqrt(torch.mean(prev * prev) + 1.0e-12).item())
    curr_level = float(torch.sqrt(torch.mean(head * head) + 1.0e-12).item())
    if not math.isfinite(prev_level) or not math.isfinite(curr_level) or curr_level <= 1.0e-8:
        return current

    start_gain = min(1.0, prev_level / curr_level)
    min_gain = math.pow(10.0, -abs(float(max_atten_db)) / 20.0)
    start_gain = max(min_gain, start_gain)
    # Ignore tiny changes; they are less audible than touching the waveform.
    if start_gain >= math.pow(10.0, -0.5 / 20.0):
        return current

    out = current.clone()
    k = torch.arange(ramp_n, device=out.device, dtype=out.dtype)
    phase = torch.tensor(math.pi, device=out.device, dtype=out.dtype) * k / float(ramp_n - 1)
    rise = 0.5 * (1.0 - torch.cos(phase))
    gain = float(start_gain) + (1.0 - float(start_gain)) * rise
    out[..., :ramp_n] = out[..., :ramp_n] * gain
    return out


def _declick_segment(previous_tail, current, sample_rate, milliseconds=12.0):
    if previous_tail is None or int(previous_tail.shape[-1]) < 2 or int(current.shape[-1]) < 2:
        return current
    n = int(round(float(milliseconds) * 0.001 * int(sample_rate)))
    n = max(2, min(n, int(current.shape[-1])))
    out = current.clone()
    prev2 = previous_tail[..., -2]
    prev1 = previous_tail[..., -1]
    first = out[..., 0]
    target = prev1 + (prev1 - prev2)
    correction = first - target
    k = torch.arange(n, device=out.device, dtype=out.dtype)
    decay = 0.5 * (
        1.0 + torch.cos(
            torch.tensor(math.pi, device=out.device, dtype=out.dtype)
            * k / float(n - 1)
        )
    )
    out[..., :n] = out[..., :n] - correction.unsqueeze(-1) * decay
    return out


def _audio_seam_tail(wave, sample_rate, milliseconds=25.0):
    if wave is None or int(wave.shape[-1]) < 2:
        return None
    n = int(round(float(milliseconds) * 0.001 * max(1, int(sample_rate))))
    n = max(2, min(n, int(wave.shape[-1])))
    return wave[..., -n:].detach().clone()


def _audio_level_for_gain_match(wave, sample_rate):
    """Stable level estimate for two decodes of the same previous clip."""
    if wave is None or int(wave.shape[-1]) < 2:
        return None
    n = int(wave.shape[-1])
    edge = min(int(round(0.100 * int(sample_rate))), max(0, n // 4))
    if n - (2 * edge) >= max(32, int(round(0.250 * int(sample_rate)))):
        x = wave[..., edge:n - edge]
    else:
        x = wave
    level = float(torch.std(x.detach().float()).item())
    if not math.isfinite(level) or level < 1.0e-5:
        return None
    return level


def _match_pair_gain_to_previous(previous_timeline, pair_previous, sample_rate):
    """Recover the gain offset introduced by independent H3 pair decodes.

    The compared tails represent the same previous clip. The resulting scalar is
    applied to the new section of the pair, preserving its internal dynamics.
    """
    if previous_timeline is None or pair_previous is None:
        return 1.0
    common = min(int(previous_timeline.shape[-1]), int(pair_previous.shape[-1]))
    if common < max(32, int(round(0.250 * int(sample_rate)))):
        return 1.0
    ref = previous_timeline[..., -common:]
    cand = pair_previous[..., -common:]
    ref_level = _audio_level_for_gain_match(ref, sample_rate)
    cand_level = _audio_level_for_gain_match(cand, sample_rate)
    if ref_level is None or cand_level is None:
        return 1.0
    gain = float(ref_level / cand_level)
    limit = 10.0 ** (12.0 / 20.0)
    return max(1.0 / limit, min(limit, gain))


def _fit_audio_segment_to_cumulative(wave, target_total, written_total):
    need = max(0, int(target_total) - int(written_total))
    if int(wave.shape[-1]) > need:
        wave = wave[..., :need]
    elif int(wave.shape[-1]) < need:
        wave = torch.nn.functional.pad(wave, (0, need - int(wave.shape[-1])))
    return wave


def _write_audio_raw(file_obj, wave):
    x = wave[0].detach().float().transpose(0, 1).cpu().contiguous()
    raw = x.numpy().astype("float32", copy=False)
    file_obj.write(memoryview(raw).cast("B"))


def _mux_final(ffmpeg, temp_video, raw_audio, output_path, sr, channels, codec, audio_bitrate, log_path):
    audio_args = ["-c:a", "flac"] if str(codec) == "FFV1 lossless" else ["-c:a", "aac", "-b:a", str(audio_bitrate)]
    cmd = [
        ffmpeg, "-y",
        "-i", str(temp_video),
        "-f", "f32le",
        "-ar", str(int(sr)),
        "-ac", str(int(channels)),
        "-i", str(raw_audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        *audio_args,
    ]
    if str(output_path).lower().endswith(".mp4"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(output_path))

    with open(log_path, "wb") as log_f:
        p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
    if p.returncode != 0:
        tail = ""
        try:
            tail = Path(log_path).read_bytes()[-12000:].decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(f"Disk Final Decode mux failed with code {p.returncode}.\n{tail}")


def _comfy_media_item(path, fps, media_type):
    """
    Build a normal ComfyUI /view media descriptor.
    media_type must be 'temp' or 'output'.
    """
    path = Path(path).resolve()

    if folder_paths is None:
        return {
            "filename": path.name,
            "subfolder": "",
            "type": str(media_type),
            "format": "video/mp4",
            "frame_rate": float(fps),
        }

    if str(media_type) == "temp":
        root = Path(folder_paths.get_temp_directory()).resolve()
    else:
        root = Path(folder_paths.get_output_directory()).resolve()

    try:
        rel = path.relative_to(root)
        subfolder = "" if str(rel.parent) == "." else str(rel.parent).replace("\\", "/")
        filename = rel.name
    except Exception:
        # Custom output directories are not served by /view. The caller should
        # publish a temp preview copy first.
        subfolder = ""
        filename = path.name

    return {
        "filename": filename,
        "subfolder": subfolder,
        "type": str(media_type),
        "format": "video/mp4",
        "frame_rate": float(fps),
    }


def _preview_temp_root():
    if folder_paths is not None:
        root = Path(folder_paths.get_temp_directory()).resolve()
    else:
        root = _ensure_cache_root() / "_preview"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _preview_temp_path(unique_id, slot=0):
    root = _preview_temp_root()
    return root / f"h3_motion_preview_{_safe_name(unique_id)}_{int(slot)}.mp4"


def _preview_temp_legacy_path(unique_id):
    return _preview_temp_root() / f"h3_motion_preview_{_safe_name(unique_id)}.mp4"


def _preview_rotation_order(unique_id):
    slots = [
        _preview_temp_path(unique_id, i) for i in range(int(PREVIEW_ROTATION_SLOTS))
    ]
    existing = [(i, p.stat().st_mtime) for i, p in enumerate(slots) if p.exists()]
    if not existing:
        return list(range(int(PREVIEW_ROTATION_SLOTS)))
    latest_idx = max(existing, key=lambda x: x[1])[0]
    return [
        (latest_idx + step) % int(PREVIEW_ROTATION_SLOTS)
        for step in range(1, int(PREVIEW_ROTATION_SLOTS) + 1)
    ]


def _reserve_preview_temp_path(unique_id):
    """Pick the next preview slot in a 3-file rotation.

    We never touch the slot that was most recently published first, because on
    Windows the browser/video player may keep it locked for a long time. We try
    the other two slots first and only reuse a slot when it can actually be
    deleted/replaced.
    """
    # Best-effort cleanup of the pre-v14.50 single preview file.
    legacy = _preview_temp_legacy_path(unique_id)
    if legacy.exists():
        try:
            legacy.unlink()
        except OSError:
            pass

    last_error = None
    for idx in _preview_rotation_order(unique_id):
        candidate = _preview_temp_path(unique_id, idx)
        if candidate.exists():
            try:
                candidate.unlink()
            except OSError as e:
                last_error = e
                continue
        return candidate

    raise PermissionError(
        "H3 preview rotation: all preview slots are currently locked by another "
        f"process for node {unique_id!r}."
    ) from last_error


def _latest_preview_temp_path(unique_id):
    candidates = [
        _preview_temp_path(unique_id, i) for i in range(int(PREVIEW_ROTATION_SLOTS))
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        legacy = _preview_temp_legacy_path(unique_id)
        if legacy.exists():
            return legacy
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def _normalize_color_adjustment(value=None):
    raw = value if isinstance(value, dict) else {}

    def _v(name, default, low, high):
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


def _color_is_neutral(value):
    c = _normalize_color_adjustment(value)
    return all(abs(float(c[k]) - 100.0) < 1e-6 for k in ("saturation", "contrast", "brightness"))


def _color_timeline(segments, fps, source_frames=0):
    fps = float(fps or FPS)
    cursor = max(0, int(source_frames or 0))
    out = []
    for i, desc in enumerate(segments or []):
        contribution = int(desc.get("frames", 0))
        if i > 0:
            contribution -= int(desc.get("trim_frames", 0))
        contribution = max(0, contribution)
        start = float(cursor / fps)
        cursor += contribution
        end = float(cursor / fps)
        adjustment = _normalize_color_adjustment(desc.get("color_adjustment"))
        out.append({
            "index": int(i),
            "start": start,
            "end": end,
            "adjustment": adjustment,
            "modified": not _color_is_neutral(adjustment),
        })
    return out


def _timeline_has_color(timeline):
    return any(bool(item.get("modified")) for item in (timeline or []))


def _ffmpeg_color_filter(timeline):
    """Build filters that closely mirror browser CSS saturate/contrast/brightness.

    Keeping the live editor and the baked FFmpeg result on the same transform
    model makes the adjustment effectively WYSIWYG while preserving a neutral
    decoded source in cache.
    """
    filters = []
    for item in timeline or []:
        if not bool(item.get("modified")):
            continue
        c = _normalize_color_adjustment(item.get("adjustment"))
        sat = float(c["saturation"]) / 100.0
        contrast = float(c["contrast"]) / 100.0
        brightness = float(c["brightness"]) / 100.0
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        enable = f"gte(t\\,{start:.6f})*lt(t\\,{end:.6f})"

        # CSS saturate() matrix (Filter Effects spec luminance coefficients).
        rr = 0.213 + 0.787 * sat
        rg = 0.715 - 0.715 * sat
        rb = 0.072 - 0.072 * sat
        gr = 0.213 - 0.213 * sat
        gg = 0.715 + 0.285 * sat
        gb = 0.072 - 0.072 * sat
        br = 0.213 - 0.213 * sat
        bg = 0.715 - 0.715 * sat
        bb = 0.072 + 0.928 * sat
        filters.append(
            "colorchannelmixer="
            f"rr={rr:.8f}:rg={rg:.8f}:rb={rb:.8f}:"
            f"gr={gr:.8f}:gg={gg:.8f}:gb={gb:.8f}:"
            f"br={br:.8f}:bg={bg:.8f}:bb={bb:.8f}:"
            f"enable='{enable}'"
        )

        # CSS contrast() followed by brightness(), combined as one affine RGB LUT.
        gain = contrast * brightness
        offset = 255.0 * (0.5 * (1.0 - contrast) * brightness)
        expr = f"clip(val*{gain:.8f}{offset:+.8f},0,255)"
        filters.append(
            "lutrgb="
            f"r='{expr}':g='{expr}':b='{expr}':enable='{enable}'"
        )
    return ",".join(filters)


def _video_reencode_args(ffmpeg, codec, crf, preset):
    if str(codec) == "H.265 / HEVC":
        return ["-c:v", "libx265", "-preset", str(preset), "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]
    if str(codec) == "FFV1 lossless":
        return ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp"]
    return _h264_encode_args(
        ffmpeg, crf, preset,
        force_cpu=(str(codec) == "H.264 CPU (libx264)"),
    )


def _apply_color_timeline_to_file(
    ffmpeg,
    source_path,
    destination_path,
    timeline,
    codec="H.264",
    crf=17,
    preset="fast",
):
    source = Path(source_path)
    destination = Path(destination_path)
    vf = _ffmpeg_color_filter(timeline)
    if not vf:
        shutil.copy2(source, destination)
        return destination

    log_path = _ensure_cache_root() / f"_color_{uuid.uuid4().hex[:10]}.log"
    if str(codec) == "H.264":
        ffmpeg = _preferred_h264_ffmpeg(ffmpeg)
    cmd = [
        ffmpeg, "-y",
        "-i", str(source),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-vf", vf,
        *_video_reencode_args(ffmpeg, codec, crf, preset),
        "-c:a", "copy",
    ]
    if str(destination).lower().endswith(".mp4"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(destination))
    try:
        with open(log_path, "wb") as log_f:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
        if proc.returncode != 0:
            tail = ""
            try:
                tail = log_path.read_bytes()[-12000:].decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"H3 color correction failed with ffmpeg code {proc.returncode}.\n{tail}")
        return destination
    finally:
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass


def _publish_full_preview(output_path, unique_id):
    """
    Put the final file under ComfyUI temp so the in-node browser player always
    has a /view-compatible URL, including when output_directory is custom.
    Uses a 3-file rotation so the UI never tries to replace the MP4 that is
    currently opened by the browser player on Windows.
    """
    src = Path(output_path).resolve()
    dst = _reserve_preview_temp_path(unique_id)

    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)
    return dst



def _saved_preview_output_path():
    """Return a unique human-readable MP4 path in the normal ComfyUI output dir."""
    if folder_paths is not None:
        root = Path(folder_paths.get_output_directory()).resolve()
    else:
        root = _ensure_cache_root() / "_saved_previews"
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return root / f"MiniMax_H3_preview_{stamp}_{uuid.uuid4().hex[:4]}.mp4"


def _ffmetadata_escape(value):
    """Escape one single-line ffmetadata value without putting JSON on argv."""
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace("=", "\\=")
    text = text.replace(";", "\\;")
    text = text.replace("#", "\\#")
    text = text.replace("\r", "")
    text = text.replace("\n", "\\\n")
    return text


def _workflow_from_extra_pnginfo(extra_pnginfo):
    """Return the serialized ComfyUI workflow carried by EXTRA_PNGINFO."""
    if isinstance(extra_pnginfo, dict):
        workflow = extra_pnginfo.get("workflow")
        if workflow is not None:
            return workflow
    return None


def _embed_final_metadata_in_place(source_path, workflow=None, prompt=None):
    """Embed ComfyUI workflow/prompt metadata without re-encoding media streams.

    Final H.264/H.265 exports are MP4 files.  The metadata is written through a
    tiny ffmetadata sidecar and ffmpeg stream-copy remux, then atomically replaces
    the original output.  Preview/cache files remain untouched.
    """
    source = Path(source_path).resolve()
    if source.suffix.lower() != ".mp4":
        return source
    if not source.exists() or not source.is_file():
        raise FileNotFoundError("H3 Final Decode: final MP4 was not found for metadata embedding.")

    metadata = {}
    if workflow is not None:
        metadata["workflow"] = workflow
    if prompt is not None:
        metadata["prompt"] = prompt
    if not metadata:
        return source

    ffmpeg = _find_ffmpeg()
    root = _ensure_cache_root()
    token = f"final_metadata_{uuid.uuid4().hex[:10]}"
    metadata_path = root / f"_{token}.ffmeta"
    log_path = root / f"_{token}.log"
    temp_path = source.with_name(source.stem + f".metadata_{uuid.uuid4().hex[:8]}" + source.suffix)

    try:
        lines = [";FFMETADATA1"]
        for key, value in metadata.items():
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            lines.append(f"{key}={_ffmetadata_escape(encoded)}")
        metadata_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg,
            "-y",
            "-i", str(source),
            "-f", "ffmetadata",
            "-i", str(metadata_path),
            "-map", "0",
            # Keep ordinary source metadata and overlay the ComfyUI tags.
            "-map_metadata", "0",
            "-map_metadata", "1",
            "-c", "copy",
            "-movflags", "use_metadata_tags+faststart",
            str(temp_path),
        ]
        with open(log_path, "wb") as log_f:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
        if proc.returncode != 0:
            tail = ""
            try:
                tail = log_path.read_bytes()[-12000:].decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(
                f"H3 Final Decode metadata embedding failed with ffmpeg code {proc.returncode}.\n{tail}"
            )
        os.replace(temp_path, source)
        return source
    finally:
        for path in (metadata_path, log_path, temp_path):
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass


def _save_preview_with_metadata(source_path, workflow=None, prompt=None, color_timeline=None):
    """Save the assembled preview to output with ComfyUI-compatible MP4 metadata.

    The rolling preview itself stays non-destructive/neutral. If per-clip color
    adjustments exist, bake them only into the saved copy, then attach the same
    `workflow` / `prompt` tags used by ComfyUI SaveVideo.
    """
    source = Path(source_path).resolve()
    if not source.exists() or not source.is_file():
        raise FileNotFoundError("H3 Save Preview: current preview file was not found.")

    ffmpeg = _find_ffmpeg()
    output = _saved_preview_output_path()
    root = _ensure_cache_root()
    token = f"save_preview_{uuid.uuid4().hex[:10]}"
    metadata_path = root / f"_{token}.ffmeta"
    log_path = root / f"_{token}.log"
    corrected_path = root / f"_{token}_color.mp4"

    metadata = {}
    if workflow is not None:
        metadata["workflow"] = workflow
    if prompt is not None:
        metadata["prompt"] = prompt

    try:
        source_for_metadata = source
        if _timeline_has_color(color_timeline):
            _apply_color_timeline_to_file(
                ffmpeg, source, corrected_path, color_timeline,
                codec="H.264", crf=17, preset="fast",
            )
            source_for_metadata = corrected_path

        lines = [";FFMETADATA1"]
        for key, value in metadata.items():
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            lines.append(f"{key}={_ffmetadata_escape(encoded)}")
        metadata_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg,
            "-y",
            "-i", str(source_for_metadata),
            "-f", "ffmetadata",
            "-i", str(metadata_path),
            "-map", "0",
            "-map_metadata", "1",
            "-c", "copy",
            "-movflags", "use_metadata_tags+faststart",
            str(output),
        ]
        with open(log_path, "wb") as log_f:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
        if proc.returncode != 0:
            tail = ""
            try:
                tail = log_path.read_bytes()[-12000:].decode("utf-8", errors="replace")
            except Exception:
                pass
            try:
                output.unlink(missing_ok=True)
            except Exception:
                pass
            raise RuntimeError(
                f"H3 Save Preview failed with ffmpeg code {proc.returncode}.\n{tail}"
            )
        return output
    finally:
        for path in (metadata_path, log_path, corrected_path):
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass



# -----------------------------------------------------------------------------
# v12.5 - progressive FULL decoded preview cache
# -----------------------------------------------------------------------------

def _decoded_preview_cache_path(data_path):
    return Path(data_path).with_suffix(".preview.mp4")


def _decoded_preview_video_cache_path(data_path):
    return Path(data_path).with_suffix(".preview.video.mp4")



def _source_working_path(data_path):
    return Path(data_path).with_suffix(".source.mkv")


def _source_preview_video_path(data_path):
    return Path(data_path).with_suffix(".source.preview.video.mp4")


def _source_meta(manifest):
    value = manifest.get("source_video") if isinstance(manifest, dict) else None
    return dict(value) if isinstance(value, dict) and str(value.get("id") or "") else None


def _ensure_source_preview_video(data_path, manifest, ffmpeg, token):
    """Create/reuse the H.264 video-only Clip 0 prefix used by live previews."""
    meta = _source_meta(manifest)
    if meta is None:
        return None
    source = _source_working_path(data_path)
    if not source.exists():
        raise FileNotFoundError("H3 Final Decode: normalized Clip 0 cache is missing.")
    target = _source_preview_video_path(data_path)
    if target.exists() and target.stat().st_size > 0:
        return target

    temp = target.with_name(target.name + f".{uuid.uuid4().hex}.tmp.mp4")
    log_path = _ensure_cache_root() / f"_{token}_source_preview.log"
    chosen_ffmpeg = _preferred_h264_ffmpeg(ffmpeg)
    enc = _h264_encode_args(chosen_ffmpeg, FULL_BATCH_H264_CACHE_CRF, FULL_BATCH_H264_CACHE_PRESET)
    cmd = [
        chosen_ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-map", "0:v:0", "-an",
        *enc, "-movflags", "+faststart", str(temp),
    ]
    try:
        with open(log_path, "wb") as log_f:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
        if proc.returncode != 0 or not temp.exists() or temp.stat().st_size <= 0:
            detail = ""
            try:
                detail = log_path.read_bytes()[-12000:].decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"H3 Final Decode: Clip 0 preview encode failed.\n{detail}")
        os.replace(temp, target)
        return target
    finally:
        temp.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)


def _source_final_video_path(data_path, export_profile):
    profile = normalize_full_batch_export_profile(export_profile)
    signature = _full_batch_export_profile_signature(profile)[:16]
    ext = _full_batch_export_profile_extension(profile)
    root = _final_segment_cache_dir(data_path)
    return root / f"source_{signature}.{ext}"


def _ensure_source_final_video(data_path, manifest, ffmpeg, export_profile, token):
    """Encode Clip 0 once into the exact final video profile; generated clips remain stream-copy."""
    meta = _source_meta(manifest)
    if meta is None:
        return None
    source = _source_working_path(data_path)
    if not source.exists():
        raise FileNotFoundError("H3 Final Decode: normalized Clip 0 cache is missing.")
    profile = normalize_full_batch_export_profile(export_profile)
    target = _source_final_video_path(data_path, profile)
    if target.exists() and target.stat().st_size > 0:
        return target

    temp = target.with_name(target.name + f".{uuid.uuid4().hex}.tmp.{target.suffix.lstrip('.')}")
    log_path = _ensure_cache_root() / f"_{token}_source_final.log"
    codec = profile["codec"]
    chosen_ffmpeg = ffmpeg
    if codec == "H.265 / HEVC":
        enc = ["-c:v", "libx265", "-preset", profile["preset"], "-crf", str(profile["crf"]), "-pix_fmt", "yuv420p"]
    elif codec == "FFV1 lossless":
        enc = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp"]
    else:
        force_cpu = codec == "H.264 CPU (libx264)"
        if not force_cpu:
            chosen_ffmpeg = _preferred_h264_ffmpeg(ffmpeg)
        enc = _h264_encode_args(chosen_ffmpeg, profile["crf"], profile["preset"], force_cpu=force_cpu)
    cmd = [
        chosen_ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-map", "0:v:0", "-an", *enc,
    ]
    if target.suffix.lower() == ".mp4":
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(temp))
    try:
        with open(log_path, "wb") as log_f:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
        if proc.returncode != 0 or not temp.exists() or temp.stat().st_size <= 0:
            detail = ""
            try:
                detail = log_path.read_bytes()[-12000:].decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"H3 Final Decode: Clip 0 final-profile encode failed.\n{detail}")
        os.replace(temp, target)
        return target
    finally:
        temp.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)


def _source_frame_count(meta):
    if not isinstance(meta, dict):
        return 0
    value = int(meta.get("frame_count", 0) or 0)
    if value <= 0:
        value = int(round(float(meta.get("duration", 0.0) or 0.0) * float(meta.get("fps", FPS) or FPS)))
    return max(0, value)


def _write_source_pcm_prefix(ffmpeg, source_path, meta, file_obj, sample_rate, channels):
    """Stream Clip 0 PCM to the final timeline without retaining the full source audio in RAM."""
    frames = _source_frame_count(meta)
    if frames <= 0:
        return 0, None
    target_samples = int(round(float(frames) / float(FPS) * int(sample_rate)))
    target_bytes = int(target_samples) * int(channels) * 4
    tail_bytes = max(2 * int(channels) * 4, int(round(0.050 * int(sample_rate))) * int(channels) * 4)
    tail = bytearray()
    written = 0

    proc = None
    if bool(meta.get("has_audio", False)) and Path(source_path).exists():
        cmd = [
            ffmpeg, "-v", "error", "-i", str(source_path), "-vn",
            "-ac", str(int(channels)), "-ar", str(int(sample_rate)),
            "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    try:
        while written < target_bytes:
            remaining = target_bytes - written
            if proc is not None and proc.stdout is not None:
                chunk = proc.stdout.read(min(1024 * 1024, remaining))
            else:
                chunk = b""
            if not chunk:
                chunk = bytes(min(1024 * 1024, remaining))
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            file_obj.write(chunk)
            written += len(chunk)
            tail.extend(chunk)
            if len(tail) > tail_bytes:
                del tail[:-tail_bytes]
        if proc is not None:
            if proc.stdout is not None:
                proc.stdout.close()
            proc.wait()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()

    previous_tail = None
    if tail:
        arr = np.frombuffer(bytes(tail), dtype=np.float32)
        usable = (arr.size // int(channels)) * int(channels)
        if usable > 0:
            arr = arr[-usable:].reshape(-1, int(channels)).T.copy()
            previous_tail = torch.from_numpy(arr).unsqueeze(0)
    return int(target_samples), previous_tail


def _validated_prefix_count(segments):
    n = 0
    for desc in segments:
        if not bool(desc.get("validated", False)):
            break
        n += 1
    return n


def _latent_payload_end(desc):
    a = desc["audio"]
    return int(a["offset"]) + int(a["nbytes"])


def _write_blob_raw(file_obj, source_path):
    source_path = Path(source_path)
    spec = {
        "offset": int(file_obj.tell()),
        "nbytes": int(source_path.stat().st_size),
    }
    with open(source_path, "rb") as src:
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            file_obj.write(chunk)
    return spec


def _copy_blob_to_file(data_path, spec, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    remaining = int(spec["nbytes"])
    with open(data_path, "rb") as src, open(destination, "wb") as dst:
        src.seek(int(spec["offset"]))
        while remaining > 0:
            chunk = src.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                raise IOError("H3 decoded-render blob is truncated.")
            dst.write(chunk)
            remaining -= len(chunk)


def _decoded_audio_meta_from_waveform(file_obj, rendered_audio):
    wave = rendered_audio["waveform"]
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.ndim != 3 or int(wave.shape[0]) != 1:
        raise ValueError(
            f"H3 progressive preview: invalid decoded audio shape {tuple(wave.shape)}."
        )
    wave = wave.detach().to(device="cpu", dtype=torch.float32).contiguous()
    spec = _write_tensor_raw(file_obj, wave)
    return {
        "storage": "audio_cache",
        "waveform": spec,
        "sample_rate": int(rendered_audio["sample_rate"]),
        "timeline_gain": 1.0,
    }


def _decoded_audio_cache_end(segments):
    end = int(_AUDIO_CACHE_START)
    for desc in segments:
        meta = desc.get("decoded_audio")
        if not isinstance(meta, dict) or meta.get("storage") != "audio_cache":
            continue
        spec = meta.get("waveform")
        if not isinstance(spec, dict):
            continue
        end = max(end, int(spec.get("offset", 0)) + int(spec.get("nbytes", 0)))
    return int(end)


def _truncate_decoded_audio_cache(data_path, segments):
    audio_path = _decoded_audio_cache_path(data_path)
    if not audio_path.exists():
        return
    _ensure_audio_cache_file(audio_path)
    truncate_at = _decoded_audio_cache_end(segments)
    with open(audio_path, "r+b", buffering=0) as f:
        f.truncate(truncate_at)
        f.flush()
        os.fsync(f.fileno())


def _cache_candidate_render(
    data_path,
    manifest_path,
    manifest,
    clip_index,
    rendered_mp4=None,
    rendered_audio=None,
    seam_shift=None,
    video_profile=None,
):
    """Persist decoded data for the current tail segment.

    The same primitive is used by Clip-by-Clip and resumable Full Batch. Video
    stays beside the latent payload in the main ``.h3cache`` while decoded PCM
    lives in the dedicated primary audio cache. Either part may be omitted, so
    Full Batch can secure the expensive VideoVAE result even when ``audio_vae``
    is not connected to the Extender.
    """
    segments = [dict(x) for x in manifest.get("segments", [])]
    idx = int(clip_index)
    if idx != len(segments) - 1:
        raise RuntimeError(
            "H3 progressive preview can cache only the current tail candidate."
        )

    desc = dict(segments[idx])
    latent_end = int(desc.get("latent_end", _latent_payload_end(desc)))

    if rendered_mp4 is not None:
        # Main cache: latent payload + video-only decoded candidate. A rerender
        # of the tail replaces any older derived blob without touching latents.
        with open(data_path, "r+b", buffering=0) as f:
            f.truncate(latent_end)
            f.seek(latent_end)
            render_spec = _write_blob_raw(f, rendered_mp4)
            segment_end = int(f.tell())
            f.flush()
            os.fsync(f.fileno())
        desc["latent_end"] = latent_end
        desc["decoded_mp4_blob"] = render_spec
        desc["segment_end"] = segment_end
        # Overwriting the decoded video also overwrites its profile identity.
        # Clip-by-Clip preview blobs intentionally have no Full-Batch-final
        # profile, while progressive Full Batch records the exact default one.
        desc.pop("decoded_video_profile", None)
        if video_profile is not None:
            desc["decoded_video_profile"] = str(video_profile)

    if rendered_audio is not None:
        # Primary decoded-audio cache: one lossless PCM tensor per clip.
        audio_path = _decoded_audio_cache_path(data_path)
        _ensure_audio_cache_file(audio_path)
        with open(audio_path, "ab", buffering=0) as af:
            audio_meta = _decoded_audio_meta_from_waveform(af, rendered_audio)
            af.flush()
            os.fsync(af.fileno())
        desc["decoded_audio"] = audio_meta

    if seam_shift is not None:
        desc["decoded_seam_shift"] = int(seam_shift)

    segments[idx] = desc
    updated = dict(manifest)
    updated["segments"] = segments
    updated["build"] = BUILD
    updated["updated_at"] = time.time()
    _write_json_atomic(manifest_path, updated)
    return updated, desc

def _encode_corrected_segment_video_mp4(
    ffmpeg,
    video,
    fps,
    target_path,
    token,
    *,
    crf=17,
    preset="ultrafast",
):
    """Encode one corrected preview segment as VIDEO ONLY.

    Keeping AAC out of the per-clip cache avoids both audio encoder priming and
    MP4 audio edit-list timestamps from ever participating in an internal join.
    The matching lossless PCM is stored in the dedicated primary audio cache.
    """
    root = _ensure_cache_root()
    video_log = root / f"_{token}_video.log"
    proc = None
    log_f = None
    try:
        h, w = int(video.shape[1]), int(video.shape[2])
        proc, log_f = _start_video_encoder(
            ffmpeg,
            target_path,
            w,
            h,
            fps,
            "H.264",
            int(crf),
            str(preset),
            video_log,
        )
        _write_image_frames(proc, video)
        _finish_process(proc, log_f, video_log, "H3 progressive cache video encoder")
        proc = None
        log_f = None
    finally:
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        try:
            if video_log.exists():
                video_log.unlink()
        except OSError:
            pass


def _encode_final_segment_video(
    ffmpeg,
    video,
    fps,
    target_path,
    token,
    export_profile,
    color_adjustment=None,
):
    """Encode one decoded clip directly to its immutable Full-Batch final profile.

    This is the only lossy video encode for that clip. Final assembly later uses
    concat demuxer + ``-c:v copy`` and therefore cannot introduce another video
    generation. Color is baked here from the same decoded RGB tensor.
    """
    profile = normalize_full_batch_export_profile(export_profile)
    root = _ensure_cache_root()
    video_log = root / f"_{token}_final_segment.log"
    proc = None
    log_f = None
    try:
        h, w = int(video.shape[1]), int(video.shape[2])
        adjustment = _normalize_color_adjustment(color_adjustment)
        video_filter = None
        if not _color_is_neutral(adjustment):
            duration = max(1.0 / float(fps), float(video.shape[0]) / float(fps))
            video_filter = _ffmpeg_color_filter([{
                "index": 0,
                "start": 0.0,
                "end": duration + (1.0 / float(fps)),
                "adjustment": adjustment,
                "modified": True,
            }])
        proc, log_f = _start_video_encoder(
            ffmpeg,
            target_path,
            w,
            h,
            fps,
            profile["codec"],
            int(profile["crf"]),
            str(profile["preset"]),
            video_log,
            video_filter=video_filter,
        )
        _write_image_frames(proc, video)
        _finish_process(proc, log_f, video_log, "H3 Full Batch final segment encoder")
        proc = None
        log_f = None
    finally:
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        try:
            video_log.unlink(missing_ok=True)
        except OSError:
            pass


def _final_segment_cache_meta_matches(desc, export_profile, color_adjustment, path, *, visible_frames=None):
    profile_sig = _full_batch_export_profile_signature(export_profile)
    color_sig = _color_adjustment_signature(color_adjustment)
    if not Path(path).exists() or Path(path).stat().st_size <= 0:
        return False
    if bool(desc.get("final_video_dirty", False)):
        return False
    if int(desc.get("final_video_cache_version", 0) or 0) != int(FULL_BATCH_FINAL_CACHE_VERSION):
        return False
    if str(desc.get("final_video_profile_signature") or "") != profile_sig:
        return False
    if str(desc.get("final_video_color_signature") or "") != color_sig:
        return False
    if visible_frames is not None and int(desc.get("final_video_visible_frames", -1)) != int(visible_frames):
        return False
    return True


def _tag_ref2va_final_segment_cache(
    manifest_path, manifest, index, export_profile, color_adjustment, *, visible_frames=None
):
    segments = [dict(x) for x in manifest.get("segments", [])]
    idx = int(index)
    if idx < 0 or idx >= len(segments):
        raise IndexError(f"H3 final segment tag: invalid clip index {idx}.")
    desc = dict(segments[idx])
    desc["final_video_cache_version"] = int(FULL_BATCH_FINAL_CACHE_VERSION)
    desc["final_video_profile_signature"] = _full_batch_export_profile_signature(export_profile)
    desc["final_video_color_signature"] = _color_adjustment_signature(color_adjustment)
    desc["final_video_codec"] = normalize_full_batch_export_profile(export_profile)["codec"]
    desc["color_adjustment"] = _normalize_color_adjustment(color_adjustment)
    if visible_frames is not None:
        desc["final_video_visible_frames"] = int(visible_frames)
    desc.pop("final_video_dirty", None)
    segments[idx] = desc
    updated = dict(manifest)
    updated["segments"] = segments
    updated["updated_at"] = time.time()
    _write_json_atomic(manifest_path, updated)
    return updated, desc


def _ensure_ref2va_final_segment_cache(
    data_path,
    manifest_path,
    manifest,
    index,
    vae,
    fps,
    ffmpeg,
    export_profile,
    *,
    progress=None,
    decoded_video=None,
    color_adjustment=None,
):
    """Ensure exactly one Ref2VA clip has a final-profile sidecar.

    Existing matching sidecars are never decoded or re-encoded. A missing/dirty
    sidecar causes VideoVAE work for this clip only.
    """
    profile = normalize_full_batch_export_profile(export_profile)
    segments = [dict(x) for x in manifest.get("segments", [])]
    idx = int(index)
    if idx < 0 or idx >= len(segments):
        raise IndexError(f"H3 final segment cache: invalid clip index {idx}.")
    desc = dict(segments[idx])
    adjustment = _normalize_color_adjustment(
        color_adjustment if color_adjustment is not None else desc.get("color_adjustment")
    )
    path = _ref2va_final_segment_cache_path(data_path, idx, profile)
    if _final_segment_cache_meta_matches(desc, profile, adjustment, path):
        return manifest, path, False

    own_decode = decoded_video is None
    video = decoded_video
    if own_decode:
        _LOG.info(
            "H3 final cache repair: decoding changed Ref2VA clip %d only", idx + 1
        )
        video, _ = _render_one_final_video_segment(
            data_path, segments, idx, vae, progress=progress
        )
    elif progress is not None:
        # The caller already paid the decode cost while producing the preview
        # checkpoint, so there is no extra VAE progress step here.
        pass

    temp = path.with_name(path.stem + f".tmp_{uuid.uuid4().hex[:8]}" + path.suffix)
    try:
        _encode_final_segment_video(
            ffmpeg,
            video,
            float(fps),
            temp,
            f"ref2va_final_{idx}_{uuid.uuid4().hex[:6]}",
            profile,
            adjustment,
        )
        os.replace(temp, path)
        from .face_refine_delivery import capture_rgb
        capture_rgb(path, video, fps, adjustment)
        manifest, _ = _tag_ref2va_final_segment_cache(
            manifest_path, manifest, idx, profile, adjustment
        )
        return manifest, path, bool(own_decode)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        if own_decode and video is not None:
            del video


def _load_cached_decoded_audio(data_path, desc):
    meta = desc.get("decoded_audio")
    if not isinstance(meta, dict):
        return None
    spec = meta.get("waveform")
    if not isinstance(spec, dict):
        return None

    if meta.get("storage") == "audio_cache":
        source_path = _decoded_audio_cache_path(data_path)
        if not source_path.exists():
            return None
        _ensure_audio_cache_file(source_path)
    else:
        # Embedded PCM from pre-primary-cache live chains remains readable.
        # There is no decode/recovery fallback: newly generated caches always
        # use the dedicated primary audio cache.
        source_path = Path(data_path)

    wave = _map_tensor(source_path, spec)
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.ndim != 3 or int(wave.shape[0]) != 1:
        raise ValueError(
            f"H3 progressive preview: invalid cached decoded audio shape {tuple(wave.shape)}."
        )
    gain = float(meta.get("timeline_gain", 1.0))
    if not math.isfinite(gain) or gain <= 0.0:
        gain = 1.0
    if abs(gain - 1.0) > 1.0e-8:
        wave = wave * gain
    return {
        "waveform": wave,
        "sample_rate": int(meta.get("sample_rate", 32000)),
    }

def _upgrade_cached_audio_gain_chain(
    data_path,
    manifest_path,
    manifest,
    audio_vae,
    fps,
):
    """Non-destructive v14.42 PCM migration to the v14.43 gain chain."""
    segments = [dict(x) for x in manifest.get("segments", [])]
    if not segments:
        return manifest

    changed = False
    first_meta = segments[0].get("decoded_audio")
    if isinstance(first_meta, dict) and "timeline_gain" not in first_meta:
        first_meta = dict(first_meta)
        first_meta["timeline_gain"] = 1.0
        segments[0]["decoded_audio"] = first_meta
        changed = True

    for i in range(1, len(segments)):
        meta = segments[i].get("decoded_audio")
        if not isinstance(meta, dict) or "timeline_gain" in meta:
            continue
        previous_cached = _load_cached_decoded_audio(data_path, segments[i - 1])
        if previous_cached is None:
            continue
        pair, prev_frames, _ = _decode_pair_audio(
            data_path, segments[i - 1], segments[i], audio_vae, fps, 0
        )
        sr = int(pair["sample_rate"])
        if sr != int(previous_cached["sample_rate"]):
            del pair
            continue
        prev_n = int(round(float(prev_frames) / float(fps) * sr))
        pair_previous = pair["waveform"][..., :prev_n]
        gain = _match_pair_gain_to_previous(
            previous_cached["waveform"], pair_previous, sr
        )
        meta = dict(meta)
        meta["timeline_gain"] = float(gain)
        segments[i]["decoded_audio"] = meta
        changed = True
        del pair, pair_previous

    if not changed:
        return manifest

    updated = dict(manifest)
    updated["segments"] = segments
    updated.pop("preview_audio_mode", None)
    updated["build"] = BUILD
    updated["updated_at"] = time.time()
    _write_json_atomic(manifest_path, updated)
    return updated


def _write_preview_pcm_audio(
    ffmpeg,
    data_path,
    segments,
    count,
    fps,
    raw_audio_path,
    token,
    individual_raw_audio_paths=None,
    individual_errors=None,
    source_meta=None,
):
    """Write exact timeline PCM for a progressive preview.

    Each clip contributes only its final corrected audio duration.  Segment
    boundaries are therefore sample-exact before ONE AAC encode is performed
    by _mux_final.  No AAC packet/padding is ever concatenated internally.
    """
    count = max(0, min(int(count), len(segments)))
    if count <= 0:
        raise ValueError("H3 progressive preview PCM builder has no segments.")
    sample_rate = None
    channels = None
    for i in range(count):
        cached = _load_cached_decoded_audio(data_path, segments[i])
        if cached is not None:
            sample_rate = int(cached["sample_rate"])
            wave = cached["waveform"]
            channels = int(wave.shape[1])
            break

    if sample_rate is None:
        # Native H3 audio output is 32 kHz stereo.  This branch exists only for
        # legacy caches where every decoded waveform predates v14.42.
        sample_rate = 32000
        channels = 2

    written_samples = 0
    cumulative_frames = 0
    previous_tail = None
    with open(raw_audio_path, "wb") as af:
        if isinstance(source_meta, dict):
            source_frames = _source_frame_count(source_meta)
            if source_frames > 0:
                source_samples, previous_tail = _write_source_pcm_prefix(
                    ffmpeg,
                    _source_working_path(data_path),
                    source_meta,
                    af,
                    sample_rate,
                    channels,
                )
                written_samples = int(source_samples)
                cumulative_frames = int(source_frames)

        for i in range(count):
            desc = segments[i]
            audio = _load_cached_decoded_audio(data_path, desc)

            if audio is not None:
                sr = int(audio["sample_rate"])
                wave = audio["waveform"]
                if int(wave.shape[1]) != int(channels):
                    raise RuntimeError("H3 progressive preview: cached audio channel count changed.")
                if sr != int(sample_rate):
                    raise RuntimeError("H3 progressive preview: cached audio sample rate changed.")
            else:
                raise RuntimeError(
                    "H3 progressive preview: decoded audio cache is missing."
                )

            if previous_tail is not None:
                wave = _smooth_segment_entry_level(previous_tail, wave, sample_rate)
                wave = _declick_segment(previous_tail, wave, sample_rate, 12.0)

            out_frames = int(desc["frames"])
            if i > 0:
                out_frames -= int(desc.get("trim_frames", 0))
            cumulative_frames += int(out_frames)
            target = int(round(float(cumulative_frames) / float(fps) * int(sample_rate)))
            wave = _fit_audio_segment_to_cumulative(
                wave, target, written_samples
            )
            _write_audio_raw(af, wave)

            # Optional Full-Batch individual-clip export taps the exact same
            # already-corrected timeline audio here. This is deliberately a
            # byte-for-byte second write of the current final segment, not a
            # second audio assembly pass. Any optional tap failure is recorded
            # for the caller and must never prevent the normal final PCM from
            # being completed.
            if individual_raw_audio_paths is not None and i < len(individual_raw_audio_paths):
                try:
                    clip_audio_path = Path(individual_raw_audio_paths[i])
                    clip_audio_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(clip_audio_path, "wb") as clip_af:
                        _write_audio_raw(clip_af, wave)
                except Exception as exc:
                    if individual_errors is not None:
                        individual_errors.append(
                            f"clip {i + 1}: {exc}"
                        )
                    else:
                        raise

            written_samples += int(wave.shape[-1])
            previous_tail = _audio_seam_tail(wave, sample_rate)
            del wave

    return int(sample_rate), int(channels), int(written_samples)


def _concat_video_stream_copy(ffmpeg, inputs, output_path, log_path):
    """Concatenate homogeneous video-only segments with zero video re-encode."""
    inputs = [Path(p) for p in inputs if p is not None and Path(p).exists()]
    if not inputs:
        raise ValueError("H3 video concat has no input.")

    if len(inputs) == 1:
        if Path(output_path).resolve() != inputs[0].resolve():
            shutil.copy2(inputs[0], output_path)
        return

    list_path = Path(log_path).with_suffix(".concat.txt")
    try:
        lines = []
        for p in inputs:
            escaped = str(p.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [
            ffmpeg, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_path),
            "-map", "0:v:0",
            "-c:v", "copy",
            "-an",
        ]
        if str(output_path).lower().endswith(".mp4"):
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(output_path))
        with open(log_path, "wb") as log_f:
            p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
        if p.returncode != 0:
            tail = ""
            try:
                tail = Path(log_path).read_bytes()[-12000:].decode(
                    "utf-8", errors="replace"
                )
            except Exception:
                pass
            raise RuntimeError(
                f"H3 video stream-copy concat failed with code {p.returncode}.\n{tail}"
            )
    finally:
        try:
            if list_path.exists():
                list_path.unlink()
        except OSError:
            pass


def _concat_mp4_video_stream_copy(ffmpeg, inputs, output_path, log_path):
    """Backward-compatible preview wrapper for H.264 MP4 checkpoints."""
    return _concat_video_stream_copy(ffmpeg, inputs, output_path, log_path)


def _assemble_progressive_preview(
    ffmpeg,
    video_inputs,
    data_path,
    segments,
    count,
    fps,
    output_path,
    token,
    source_meta=None,
):
    """Assemble a full preview with video stream-copy + one AAC encode."""
    root = _ensure_cache_root()
    temp_video = root / f"_{token}_joined_video.mp4"
    raw_audio = root / f"_{token}_joined_audio.f32le"
    video_log = root / f"_{token}_video_concat.log"
    mux_log = root / f"_{token}_audio_mux.log"
    try:
        _concat_mp4_video_stream_copy(
            ffmpeg, video_inputs, temp_video, video_log
        )
        sr, channels, _ = _write_preview_pcm_audio(
            ffmpeg,
            data_path,
            segments,
            count,
            fps,
            raw_audio,
            token,
            source_meta=source_meta,
        )
        if Path(output_path).exists():
            Path(output_path).unlink()
        _mux_final(
            ffmpeg,
            temp_video,
            raw_audio,
            output_path,
            sr,
            channels,
            "H.264",
            "192k",
            mux_log,
        )
    finally:
        for p in (temp_video, raw_audio, video_log, mux_log):
            try:
                if Path(p).exists():
                    Path(p).unlink()
            except OSError:
                pass


def _render_one_final_video_segment(
    data_path,
    segments,
    index,
    vae,
    progress=None,
):
    i = int(index)
    curr = segments[i]

    if i == 0:
        v = _load_segment_video(data_path, curr)
        video = vae.decode(v)
        if progress is not None:
            progress.advance()
        if video.ndim == 5:
            video = video.reshape(
                -1, video.shape[-3], video.shape[-2], video.shape[-1]
            )
        source_frames = int(curr.get("source_frames", curr.get("frames", 0)) or 0)
        visible_frames = int(curr.get("frames", source_frames) or source_frames)
        visible_offset = int(curr.get("visible_offset", 0) or 0)
        if int(video.shape[0]) != source_frames:
            raise RuntimeError(
                f"H3 progressive preview: clip 1 decoded {video.shape[0]}, "
                f"expected source frames {source_frames}."
            )
        if visible_offset < 0 or visible_offset + visible_frames > source_frames:
            raise RuntimeError(
                "H3 progressive preview: Clip 1 visible window lies outside its source latent."
            )
        if visible_offset or visible_frames != source_frames:
            video = video[visible_offset:visible_offset + visible_frames]
        del v
        return video, 0

    prev = segments[i - 1]
    chain, meta = _build_pair_video(data_path, prev, curr)
    decoded, previous_raw, current_raw, shift = _decode_pair_video(
        vae, chain, meta
    )
    # The latent seam pair is no longer needed once VAE decode returned.  Drop
    # it before photometric work so latent + large RGB temporaries do not overlap.
    del chain
    if progress is not None:
        progress.advance()
    current_video = _correct_current_segment(previous_raw, current_raw)
    current_video = _flatten_seam_transient(previous_raw, current_video)
    current_video = stabilize_seam(previous_raw, current_video)
    del decoded, previous_raw, current_raw
    return current_video, int(shift)


def _render_one_final_audio_segment(
    data_path,
    segments,
    index,
    audio_vae,
    fps,
    seam_shift,
    progress=None,
):
    """Decode exactly one final audio segment for a known video seam shift."""
    i = int(index)
    curr = segments[i]

    if i == 0:
        audio = _decode_single_audio(data_path, curr, audio_vae, fps)
        if progress is not None:
            progress.advance()
        return audio

    prev = segments[i - 1]
    pair_audio, prev_frames, curr_frames = _decode_pair_audio(
        data_path,
        prev,
        curr,
        audio_vae,
        fps,
        int(seam_shift),
    )
    if progress is not None:
        progress.advance()
    sr = int(pair_audio["sample_rate"])
    wave = pair_audio["waveform"]

    prev_samples = int(round(float(prev_frames) / float(fps) * sr))
    previous_audio = wave[..., :prev_samples]
    current_audio = wave[..., prev_samples:]

    previous_cached = _load_cached_decoded_audio(data_path, prev)
    if previous_cached is not None and int(previous_cached["sample_rate"]) == sr:
        gain = _match_pair_gain_to_previous(
            previous_cached["waveform"], previous_audio, sr
        )
        if abs(gain - 1.0) > 1.0e-8:
            current_audio = current_audio * gain

    # The click repair is deliberately deferred to full PCM assembly, where
    # the exact previous timeline tail is known.
    wanted = int(round(float(curr_frames) / float(fps) * sr))
    current_audio = _fit_audio_segment_to_cumulative(
        current_audio, wanted, 0
    )

    audio = {
        "waveform": current_audio,
        "sample_rate": sr,
    }

    del pair_audio, wave, previous_audio
    return audio


def _render_one_final_segment(
    data_path,
    segments,
    index,
    vae,
    audio_vae,
    fps,
    progress=None,
):
    """Compatibility helper returning one video+audio segment.

    Memory-sensitive progressive-preview code calls the video/audio helpers
    separately so the large VideoVAE pair can be encoded and released before
    AudioVAE work starts.
    """
    i = int(index)
    video, shift = _render_one_final_video_segment(
        data_path, segments, i, vae, progress=progress
    )
    audio = _render_one_final_audio_segment(
        data_path,
        segments,
        i,
        audio_vae,
        fps,
        int(shift),
        progress=progress,
    )
    return video, audio, int(shift)


def _video_editor_output_connected(prompt, unique_id, output_slot=1):
    """Return True when this Final Decode output slot is present in the queued graph.

    The Video Editor connection is intentionally detected from ComfyUI's queued
    prompt rather than from frontend state, so a connected editor reliably asks
    for per-clip media even after refresh/restart.  The normal video output keeps
    slot 0; the editor batch is appended at slot 1 for workflow compatibility.
    """
    if not isinstance(prompt, dict) or unique_id is None:
        return False
    owner = str(unique_id)
    wanted_slot = int(output_slot)
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for value in inputs.values():
            if (
                isinstance(value, (list, tuple))
                and len(value) == 2
                and str(value[0]) == owner
            ):
                try:
                    if int(value[1]) == wanted_slot:
                        return True
                except Exception:
                    continue
    return False


def _video_editor_batch_id(data_path, segment_paths, segments, export_profile):
    """Stable id for one exact Full-Batch media state.

    Re-running Final Decode without changing the cache must not duplicate the
    same batch in the editor.  Rebuilt sidecars/cache data change their file
    identity and therefore produce a new id that can be imported deliberately.
    """
    def file_identity(path):
        path = Path(path)
        try:
            stat = path.stat()
            return [str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)]
        except OSError:
            return [str(path.resolve()), -1, -1]

    cache_identity = file_identity(data_path)
    payload = {
        "cache": cache_identity,
        "profile": normalize_full_batch_export_profile(export_profile),
        "segments": [],
    }
    for index, (path, desc) in enumerate(zip(segment_paths, segments)):
        audio = desc.get("decoded_audio") if isinstance(desc, dict) else None
        payload["segments"].append({
            "index": int(index + 1),
            "clip_id": str(desc.get("clip_id") or "") if isinstance(desc, dict) else "",
            "frames": int(desc.get("frames", 0) or 0) if isinstance(desc, dict) else 0,
            "trim_frames": int(desc.get("trim_frames", 0) or 0) if isinstance(desc, dict) else 0,
            "video": file_identity(path),
            "audio": audio if isinstance(audio, dict) else None,
        })
    import hashlib
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _video_editor_legacy_source_id(data_path):
    """3.0.9 identifier, retained only for migrating saved editor projects."""
    import hashlib
    raw = f"MiniMaxH3Extender|{Path(data_path).resolve()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _video_editor_cache_variants(data_path):
    """Canonical path and all three mode-specific cache paths for one node.

    Motion ON/OFF and FL2VA have distinct physical caches but must identify a
    single editor connection. Never merge different Extender node owners.
    """
    path = Path(data_path).resolve()
    stem = path.stem
    for suffix in ("_ref2va_independent", "_fl2va"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    canonical = path.with_name(stem + path.suffix)
    return (canonical, canonical.with_name(stem + "_fl2va" + path.suffix),
            canonical.with_name(stem + "_ref2va_independent" + path.suffix))


def _video_editor_source_id(data_path):
    """Mode-independent identity of the physical Extender node cache owner."""
    return _video_editor_legacy_source_id(_video_editor_cache_variants(data_path)[0])


def _video_editor_source_aliases(data_path):
    primary = _video_editor_source_id(data_path)
    return [alias for alias in dict.fromkeys(
        _video_editor_legacy_source_id(path) for path in _video_editor_cache_variants(data_path)
    ) if alias != primary]


_EDITOR_SYNC_REVISION_LOCK = threading.Lock()
_EDITOR_SYNC_LAST_REVISION = 0


def _video_editor_next_revision():
    """Strictly ordered snapshots within a process, also safe across restarts."""
    import time
    global _EDITOR_SYNC_LAST_REVISION
    with _EDITOR_SYNC_REVISION_LOCK:
        _EDITOR_SYNC_LAST_REVISION = max(time.time_ns(), _EDITOR_SYNC_LAST_REVISION + 1)
        return str(_EDITOR_SYNC_LAST_REVISION)


def _video_editor_project_order(manifest, segments):
    """Return stable logical clip order, including uncached cards when known."""
    for key in ("editor_clip_order", "extender_clip_ids"):
        values = [str(x) for x in list((manifest or {}).get(key) or []) if str(x)]
        if values:
            return values
    ordered = []
    for desc in segments or []:
        clip_id = str((desc or {}).get("clip_id") or "")
        if clip_id and clip_id not in ordered:
            ordered.append(clip_id)
    return ordered


def _video_editor_render_id(segment_path, desc, export_profile, out_frames):
    """Stable identity of one logical rendered clip, independent of export folder."""
    import hashlib
    path = Path(segment_path)
    try:
        stat = path.stat()
        video_identity = [str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)]
    except OSError:
        video_identity = [str(path.resolve()), -1, -1]
    audio = (desc or {}).get("decoded_audio")
    payload = {
        "clip_id": str((desc or {}).get("clip_id") or ""),
        "frames": int(out_frames),
        "video": video_identity,
        "audio": audio if isinstance(audio, dict) else None,
        "profile": normalize_full_batch_export_profile(export_profile),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _video_editor_batch_payload(
    *, data_path, manifest, segment_paths, segments, clip_paths, wav_paths, fps, export_profile, sync_mode
):
    """Build an editor sync payload keyed by stable source/clip ids."""
    source_id = _video_editor_source_id(data_path)
    project_order = _video_editor_project_order(manifest, segments)
    rank = {clip_id: i for i, clip_id in enumerate(project_order)}
    editor_clips = []
    for i, (segment_path, video_path, audio_path, desc) in enumerate(
        zip(segment_paths, clip_paths, wav_paths, segments)
    ):
        clip_id = str(desc.get("clip_id") or f"clip_{i + 1}")
        out_frames = int(desc.get("frames", 0) or 0)
        if i > 0:
            out_frames -= int(desc.get("trim_frames", 0) or 0)
        order_index = int(rank.get(clip_id, i))
        editor_clips.append({
            "index": int(order_index + 1),
            "clip_id": clip_id,
            "render_id": _video_editor_render_id(
                segment_path, desc, export_profile, max(0, int(out_frames))
            ),
            "label": f"Clip {order_index + 1}",
            "video_path": str(Path(video_path).resolve()),
            "audio_path": str(Path(audio_path).resolve()),
            "frames": max(0, int(out_frames)),
            "duration": max(0.0, float(out_frames) / float(fps)),
        })
    batch_id = _video_editor_batch_id(data_path, segment_paths, segments, export_profile)
    return {
        "version": 2,
        "source": "MiniMaxH3Extender",
        "source_id": str(source_id),
        "source_aliases": _video_editor_source_aliases(data_path),
        "batch_id": str(batch_id),
        "snapshot_revision": _video_editor_next_revision(),
        "state_complete": True,
        "sync_mode": str(sync_mode),
        "project_order": project_order,
        "fps": float(fps),
        "clips": editor_clips,
    }


def _export_video_editor_batch_from_cached_segments(
    *, ffmpeg, segment_paths, data_path, manifest, segments, fps, output_path,
    export_profile, audio_bitrate, token, workflow=None, prompt=None, source_meta=None,
    sync_mode="incremental"
):
    """Materialize MP4 + WAV media for editor sync from existing final caches.

    This never samples or VAE-decodes a clip. Video comes from exact-final
    sidecars and audio comes from the existing decoded PCM cache.
    """
    root = _ensure_cache_root()
    segment_paths = [Path(p) for p in segment_paths]
    segments = [dict(x) for x in segments]
    if len(segment_paths) != len(segments) or not segments:
        raise ValueError("H3 Video Editor bridge: invalid cached segment set.")
    raw_audio = root / f"_{token}_editor_audio.f32le"
    individual_audio_paths = [
        root / f"_{token}_editor_clip_{i + 1:04d}.f32le"
        for i in range(len(segments))
    ]
    errors = []
    try:
        sr, channels, _ = _write_preview_pcm_audio(
            ffmpeg, data_path, segments, len(segments), float(fps), raw_audio, token,
            individual_raw_audio_paths=individual_audio_paths,
            individual_errors=errors,
            source_meta=source_meta,
        )
        if errors:
            raise RuntimeError("H3 Video Editor audio capture failed: " + "; ".join(errors))
        _clips_dir, clip_paths, wav_paths = _export_individual_final_clips_from_pcm(
            ffmpeg=ffmpeg,
            segment_paths=segment_paths,
            individual_audio_paths=individual_audio_paths,
            output_path=output_path,
            export_profile=export_profile,
            audio_bitrate=audio_bitrate,
            sample_rate=sr,
            channels=channels,
            token=f"{token}_editor_individual",
            workflow=workflow,
            prompt=prompt,
            progress=None,
            save_wav=True,
            editor_temporary=True,
        )
        batch = _video_editor_batch_payload(
            data_path=data_path,
            manifest=manifest,
            segment_paths=segment_paths,
            segments=segments,
            clip_paths=clip_paths,
            wav_paths=wav_paths,
            fps=float(fps),
            export_profile=export_profile,
            sync_mode=sync_mode,
        )
        batch["editor_temp_dir"] = str(_clips_dir.resolve())
        return batch
    finally:
        for item in [raw_audio, *individual_audio_paths]:
            try:
                Path(item).unlink(missing_ok=True)
            except OSError:
                pass


def _raw_f32le_to_wav(ffmpeg, raw_audio, output_path, sample_rate, channels, log_path):
    """Wrap exact final float32 PCM in a lossless WAV file for the Video Editor."""
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", str(int(sample_rate)), "-ac", str(int(channels)),
        "-i", str(raw_audio), "-vn", "-c:a", "pcm_f32le", str(output_path),
    ]
    with open(log_path, "wb") as log_f:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_f)
    if proc.returncode != 0 or not Path(output_path).exists() or Path(output_path).stat().st_size <= 0:
        detail = ""
        try:
            detail = Path(log_path).read_bytes()[-12000:].decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(
            f"H3 Video Editor audio export failed with ffmpeg code {proc.returncode}.\n{detail}"
        )


def _export_final_from_exact_segment_caches(
    ffmpeg,
    segment_paths,
    data_path,
    segments,
    fps,
    output_path,
    export_profile,
    audio_bitrate,
    token,
    *,
    save_individual_clips=False,
    editor_batch_requested=False,
    workflow=None,
    prompt=None,
    progress=None,
    source_meta=None,
    source_segment_path=None,
    manifest=None,
):
    """Mux a Full-Batch final from already-final video segments.

    Video operations are strictly packet-copy: per-clip exact-profile caches are
    concat-demuxed with ``-c:v copy`` and the resulting stream is copied again
    while the lossless PCM cache is encoded to the requested audio format.

    When individual clip export is enabled, the exact already-processed audio
    contribution of each clip is tapped while this single final PCM timeline is
    being written. The individual exports then mux those captured PCM pieces
    with the same final video sidecars; audio is never assembled a second time.
    """
    profile = normalize_full_batch_export_profile(export_profile)
    root = _ensure_cache_root()
    extension = _full_batch_export_profile_extension(profile)
    joined_video = root / f"_{token}_joined_exact.{extension}"
    raw_audio = root / f"_{token}_final_audio.f32le"
    concat_log = root / f"_{token}_exact_concat.log"
    mux_log = root / f"_{token}_final_mux.log"
    individual_audio_paths = []
    individual_audio_errors = []
    individual_export_info = {}

    if bool(save_individual_clips) or bool(editor_batch_requested):
        individual_audio_paths = [
            root / f"_{token}_clip_{i + 1:04d}.f32le"
            for i in range(len(segments))
        ]

    try:
        final_video_inputs = list(segment_paths)
        if source_segment_path is not None:
            final_video_inputs.insert(0, Path(source_segment_path))
        _concat_video_stream_copy(ffmpeg, final_video_inputs, joined_video, concat_log)
        sr, channels, _ = _write_preview_pcm_audio(
            ffmpeg,
            data_path,
            segments,
            len(segments),
            float(fps),
            raw_audio,
            token,
            individual_raw_audio_paths=(
                individual_audio_paths if (bool(save_individual_clips) or bool(editor_batch_requested)) else None
            ),
            individual_errors=individual_audio_errors,
            source_meta=source_meta,
        )
        _mux_final(
            ffmpeg,
            joined_video,
            raw_audio,
            output_path,
            sr,
            channels,
            profile["codec"],
            audio_bitrate,
            mux_log,
        )

        # The assembled final is already safely on disk before optional clip
        # export begins. Any failure here is reported but never invalidates it.
        if bool(save_individual_clips) or bool(editor_batch_requested):
            if individual_audio_errors:
                message = (
                    "H3 individual clip audio capture failed: "
                    + "; ".join(individual_audio_errors)
                )
                _LOG.error("%s (assembled video preserved)", message)
                individual_export_info = {"individual_clips_error": message}
                if bool(editor_batch_requested):
                    individual_export_info["video_editor_batch"] = {
                        "version": 1,
                        "source": "MiniMaxH3Extender",
                        "source_id": _video_editor_source_id(data_path),
                        "batch_id": _video_editor_batch_id(data_path, segment_paths, segments, profile),
                        "sync_mode": "full",
                        "project_order": _video_editor_project_order(manifest or {}, segments),
                        "fps": float(fps),
                        "clips": [],
                        "error": message,
                    }
            else:
                try:
                    clips_dir, clip_paths, wav_paths = _export_individual_final_clips_from_pcm(
                        ffmpeg=ffmpeg,
                        segment_paths=segment_paths,
                        individual_audio_paths=individual_audio_paths,
                        output_path=output_path,
                        export_profile=profile,
                        audio_bitrate=audio_bitrate,
                        sample_rate=sr,
                        channels=channels,
                        token=f"{token}_individual",
                        workflow=workflow,
                        prompt=prompt,
                        progress=progress,
                        save_wav=bool(editor_batch_requested),
                        editor_temporary=bool(editor_batch_requested and not save_individual_clips),
                    )
                    individual_export_info = {
                        "individual_clips_dir": str(clips_dir),
                        "individual_clips_count": int(len(clip_paths)),
                    }
                    if bool(editor_batch_requested):
                        individual_export_info["video_editor_batch"] = _video_editor_batch_payload(
                            data_path=data_path,
                            manifest=(manifest or {"segments": segments}),
                            segment_paths=segment_paths,
                            segments=segments,
                            clip_paths=clip_paths,
                            wav_paths=wav_paths,
                            fps=float(fps),
                            export_profile=profile,
                            sync_mode="full",
                        )
                        if not save_individual_clips:
                            individual_export_info["video_editor_batch"]["editor_temp_dir"] = str(clips_dir.resolve())
                            individual_export_info.pop("individual_clips_dir", None)
                            individual_export_info.pop("individual_clips_count", None)
                    _LOG.info(
                        "H3 individual clips exported: clips=%d dir=%s editor=%s",
                        len(clip_paths), clips_dir, bool(editor_batch_requested),
                    )
                except Exception as exc:
                    _LOG.error(
                        "H3 individual clip export failed (assembled video preserved): %s",
                        exc,
                    )
                    individual_export_info = {"individual_clips_error": str(exc)}
                    if bool(editor_batch_requested):
                        individual_export_info["video_editor_batch"] = {
                            "version": 1,
                            "source": "MiniMaxH3Extender",
                            "source_id": _video_editor_source_id(data_path),
                            "batch_id": _video_editor_batch_id(data_path, segment_paths, segments, profile),
                            "sync_mode": "full",
                            "project_order": _video_editor_project_order(manifest or {}, segments),
                            "fps": float(fps),
                            "clips": [],
                            "error": str(exc),
                        }

        return "exact_segment_stream_copy", individual_export_info
    finally:
        cleanup = [joined_video, raw_audio, concat_log, mux_log, *individual_audio_paths]
        for item in cleanup:
            try:
                Path(item).unlink(missing_ok=True)
            except OSError:
                pass



def _next_individual_clips_dir(output_path):
    """Allocate a sibling directory for one final video's per-clip exports."""
    output_path = Path(output_path)
    base = output_path.parent / f"{output_path.stem}_clips"
    if not base.exists():
        return base
    for i in range(1, 1000000):
        candidate = output_path.parent / f"{output_path.stem}_clips_{i:05d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("Disk Final Decode: could not allocate individual clips directory.")


def _export_individual_final_clips_from_pcm(
    ffmpeg,
    segment_paths,
    individual_audio_paths,
    output_path,
    export_profile,
    audio_bitrate,
    sample_rate,
    channels,
    token,
    *,
    workflow=None,
    prompt=None,
    progress=None,
    save_wav=False,
    editor_temporary=False,
):
    """Mux already-final video sidecars with PCM captured during final assembly.

    No audio is decoded, corrected, trimmed or rebuilt here. Each PCM file was
    written by ``_write_preview_pcm_audio`` from the exact processed waveform
    that was simultaneously appended to the assembled video's final PCM.
    Video remains packet-copy only.
    """
    profile = normalize_full_batch_export_profile(export_profile)
    segment_paths = [Path(p) for p in segment_paths]
    individual_audio_paths = [Path(p) for p in individual_audio_paths]
    if len(segment_paths) != len(individual_audio_paths):
        raise ValueError(
            "H3 individual clip export: video/audio segment count mismatch."
        )
    if not segment_paths:
        return None, [], []

    extension = _full_batch_export_profile_extension(profile)
    if editor_temporary:
        # This batch is an intermediate bridge payload, not a user-requested
        # individual-clip export. The Video Editor copies its media to its
        # managed store before deleting the temporary source directory.
        temporary_root = _ensure_cache_root() / "_editor_sync_temp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        final_dir = temporary_root / f"editor_sync_{uuid.uuid4().hex}"
    else:
        final_dir = _next_individual_clips_dir(output_path)
    staging_dir = final_dir.with_name(f".{final_dir.name}.{uuid.uuid4().hex[:10]}.tmp")
    staging_dir.mkdir(parents=True, exist_ok=False)
    staged_outputs = []
    staged_wavs = []

    try:
        for i, (video_path, raw_audio) in enumerate(
            zip(segment_paths, individual_audio_paths)
        ):
            if not video_path.exists() or video_path.stat().st_size <= 0:
                raise FileNotFoundError(
                    f"H3 individual clip export: final video sidecar for clip {i + 1} is missing."
                )
            if not raw_audio.exists() or raw_audio.stat().st_size <= 0:
                raise FileNotFoundError(
                    f"H3 individual clip export: captured final audio for clip {i + 1} is missing."
                )

            mux_log = Path(raw_audio).with_suffix(".mux.log")
            clip_name = f"{Path(output_path).stem}_clip_{i + 1:03d}.{extension}"
            clip_output = staging_dir / clip_name
            try:
                _mux_final(
                    ffmpeg,
                    video_path,
                    raw_audio,
                    clip_output,
                    int(sample_rate),
                    int(channels),
                    profile["codec"],
                    audio_bitrate,
                    mux_log,
                )
                _embed_final_metadata_in_place(
                    clip_output, workflow=workflow, prompt=prompt
                )
                staged_outputs.append(clip_output)
                if bool(save_wav):
                    wav_output = staging_dir / f"{Path(output_path).stem}_clip_{i + 1:03d}.wav"
                    wav_log = Path(raw_audio).with_suffix(".wav.log")
                    try:
                        _raw_f32le_to_wav(
                            ffmpeg, raw_audio, wav_output, sample_rate, channels, wav_log
                        )
                        staged_wavs.append(wav_output)
                    finally:
                        try:
                            wav_log.unlink(missing_ok=True)
                        except OSError:
                            pass
            finally:
                try:
                    mux_log.unlink(missing_ok=True)
                except OSError:
                    pass

            if progress is not None:
                progress.advance()

        if editor_temporary:
            (staging_dir / ".h3_editor_sync.marker").write_text("MiniMaxH3EditorSyncV1", encoding="utf-8")
        os.replace(staging_dir, final_dir)
        outputs = [final_dir / item.name for item in staged_outputs]
        wav_outputs = [final_dir / item.name for item in staged_wavs]
        return final_dir, outputs, wav_outputs
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _full_batch_manifest_export_profile(manifest, requested_profile=None):
    stored = manifest.get("full_batch_export_profile") if isinstance(manifest, dict) else None
    if isinstance(stored, dict):
        return normalize_full_batch_export_profile(stored)
    if requested_profile is not None:
        return normalize_full_batch_export_profile(requested_profile)
    return normalize_full_batch_export_profile()


def _resolve_full_batch_export_profile(manifest_path, manifest, requested_profile, *, context="H3 Full Batch"):
    """Resolve the active Full-Batch export profile.

    An interrupted/in-progress checkpoint must keep the profile it already
    started with so the resumed batch remains internally consistent. Outside an
    active checkpoint, a new CRF/preset/codec selection is treated as the start
    of a fresh Full Batch: the manifest adopts the requested profile and exact
    final sidecars are rebuilt clip-by-clip on demand.
    """
    requested = normalize_full_batch_export_profile(requested_profile)
    manifest = dict(manifest or {})
    stored_raw = manifest.get("full_batch_export_profile")
    if not isinstance(stored_raw, dict):
        manifest["full_batch_export_profile"] = requested
        manifest["updated_at"] = time.time()
        _write_json_atomic(manifest_path, manifest)
        return manifest, requested

    stored = normalize_full_batch_export_profile(stored_raw)
    stored_sig = _full_batch_export_profile_signature(stored)
    requested_sig = _full_batch_export_profile_signature(requested)
    if stored_sig == requested_sig:
        return manifest, stored

    checkpoint_active = bool(
        manifest.get("batch_in_progress", False)
        or manifest.get("batch_interrupted", False)
    )
    if checkpoint_active:
        _LOG.warning(
            "%s: keeping active checkpoint export profile %s CRF %s %s; "
            "ignoring requested %s CRF %s %s until a fresh Full Batch starts.",
            str(context),
            stored["codec"], int(stored["crf"]), stored["preset"],
            requested["codec"], int(requested["crf"]), requested["preset"],
        )
        return manifest, stored

    manifest["full_batch_export_profile"] = requested
    manifest["updated_at"] = time.time()
    _write_json_atomic(manifest_path, manifest)
    _LOG.info(
        "%s: adopting new Full Batch export profile %s CRF %s %s "
        "(previous %s CRF %s %s). Exact-final segment caches will be rebuilt clip-by-clip as needed.",
        str(context),
        requested["codec"], int(requested["crf"]), requested["preset"],
        stored["codec"], int(stored["crf"]), stored["preset"],
    )
    return manifest, requested


def cache_full_batch_ref2va_segment(
    data_path,
    manifest_path,
    clip_index,
    vae,
    audio_vae,
    fps,
    export_profile=None,
    color_adjustment=None,
):
    """Decode/cache one Ref2VA Full-Batch clip exactly once.

    The decoded RGB result feeds two independent caches while it is still in
    memory: a neutral H.264 browser-preview checkpoint and, when a Full-Batch
    export profile is available, the exact final-profile sidecar. The latter is
    what Final Decode concatenates with ``-c:v copy``.
    """
    data_path = Path(data_path)
    manifest_path = Path(manifest_path)
    manifest = _load_manifest_from_paths(data_path, manifest_path)
    if manifest is None:
        raise FileNotFoundError("H3 Full Batch cache: manifest disappeared.")

    segments = [dict(x) for x in manifest.get("segments", [])]
    idx = int(clip_index)
    if idx < 0 or idx >= len(segments):
        raise IndexError(f"H3 Full Batch cache: invalid clip index {idx}.")

    desc = dict(segments[idx])
    adjustment = _normalize_color_adjustment(
        color_adjustment if color_adjustment is not None else desc.get("color_adjustment")
    )
    profile = (
        normalize_full_batch_export_profile(export_profile)
        if export_profile is not None
        else None
    )
    is_tail = idx == len(segments) - 1
    video_ready = isinstance(desc.get("decoded_mp4_blob"), dict)
    shift_ready = idx == 0 or "decoded_seam_shift" in desc
    cached_audio = _load_cached_decoded_audio(data_path, desc)
    audio_ready = cached_audio is not None
    if cached_audio is not None:
        del cached_audio

    # Ref2VA's embedded preview blob can only be rewritten safely at the physical
    # tail. The exact-final sidecar is external, so even a legacy middle clip can
    # be repaired independently without touching any following latent payload.
    if not is_tail and not (video_ready and shift_ready):
        if profile is not None:
            ffmpeg = _find_ffmpeg()
            manifest, _, _ = _ensure_ref2va_final_segment_cache(
                data_path, manifest_path, manifest, idx, vae, float(fps), ffmpeg,
                profile, color_adjustment=adjustment,
            )
        return manifest, {
            "video_cached": bool(video_ready),
            "audio_cached": bool(audio_ready),
            "seam_shift": int(desc.get("decoded_seam_shift", 0) or 0),
            "final_cached": bool(profile is not None),
            "deferred": True,
        }

    rendered_video = None
    rendered_audio = None
    seam_shift = int(desc.get("decoded_seam_shift", 0) or 0)
    temp_root = _ensure_cache_root()
    token = f"fullbatch_ref_{idx}_{uuid.uuid4().hex[:8]}"
    temp_mp4 = temp_root / f"_{token}.mp4"
    ffmpeg = None

    try:
        if not video_ready or not shift_ready:
            rendered_video, seam_shift = _render_one_final_video_segment(
                data_path, segments, idx, vae
            )
            rendered_mp4 = None
            video_profile = None
            if not video_ready:
                ffmpeg = _find_ffmpeg()
                _encode_corrected_segment_video_mp4(
                    ffmpeg,
                    rendered_video,
                    float(fps),
                    temp_mp4,
                    token,
                    crf=FULL_BATCH_H264_CACHE_CRF,
                    preset=FULL_BATCH_H264_CACHE_PRESET,
                )
                rendered_mp4 = temp_mp4
                video_profile = FULL_BATCH_H264_CACHE_PROFILE

            # Commit the neutral browser checkpoint first. This is the only
            # write that touches the append-only .h3cache body.
            manifest, desc = _cache_candidate_render(
                data_path,
                manifest_path,
                manifest,
                idx,
                rendered_mp4=rendered_mp4,
                seam_shift=int(seam_shift),
                video_profile=video_profile,
            )
            segments = [dict(x) for x in manifest.get("segments", [])]
            desc = dict(segments[idx])
            video_ready = isinstance(desc.get("decoded_mp4_blob"), dict)
            shift_ready = idx == 0 or "decoded_seam_shift" in desc

        # While the decoded RGB tensor is still resident, encode the exact final
        # segment directly. If the neutral preview was already cached, this helper
        # decodes only this one clip when its final sidecar is missing/dirty.
        if profile is not None:
            if ffmpeg is None:
                ffmpeg = _find_ffmpeg()
            manifest, _final_path, _final_decoded = _ensure_ref2va_final_segment_cache(
                data_path,
                manifest_path,
                manifest,
                idx,
                vae,
                float(fps),
                ffmpeg,
                profile,
                decoded_video=rendered_video,
                color_adjustment=adjustment,
            )
            segments = [dict(x) for x in manifest.get("segments", [])]
            desc = dict(segments[idx])

        # Release the large VideoVAE RGB tensor before AudioVAE work starts.
        if rendered_video is not None:
            del rendered_video
            rendered_video = None

        can_cache_audio = bool(audio_vae is not None)
        if can_cache_audio and idx > 0:
            previous_audio = _load_cached_decoded_audio(data_path, segments[idx - 1])
            can_cache_audio = previous_audio is not None
            if previous_audio is not None:
                del previous_audio
        if can_cache_audio and not audio_ready:
            rendered_audio = _render_one_final_audio_segment(
                data_path,
                segments,
                idx,
                audio_vae,
                float(fps),
                int(seam_shift),
            )
            manifest, desc = _cache_candidate_render(
                data_path,
                manifest_path,
                manifest,
                idx,
                rendered_audio=rendered_audio,
                seam_shift=int(seam_shift),
            )
            cached_audio = _load_cached_decoded_audio(data_path, desc)
            audio_ready = cached_audio is not None
            if cached_audio is not None:
                del cached_audio

        final_ready = False
        if profile is not None:
            latest_segments = [dict(x) for x in manifest.get("segments", [])]
            latest_desc = latest_segments[idx]
            final_path = _ref2va_final_segment_cache_path(data_path, idx, profile)
            final_ready = _final_segment_cache_meta_matches(
                latest_desc, profile, adjustment, final_path
            )

        return manifest, {
            "video_cached": bool(video_ready),
            "audio_cached": bool(audio_ready),
            "final_cached": bool(final_ready),
            "seam_shift": int(seam_shift),
            "deferred": False,
        }
    finally:
        if rendered_video is not None:
            del rendered_video
        if rendered_audio is not None:
            del rendered_audio
        try:
            temp_mp4.unlink(missing_ok=True)
        except OSError:
            pass


def _ensure_ref2va_audio_cache(
    data_path,
    manifest_path,
    manifest,
    vae,
    audio_vae,
    fps,
    count=None,
    progress=None,
):
    """Append only missing Ref2VA decoded PCM entries in timeline order.

    Fresh resumable Full Batch runs normally create these entries while each
    clip is completed. If ``audio_vae`` was not connected to the Extender, Final
    Decode fills only the missing PCM here. Persisted ``decoded_seam_shift``
    metadata means this path does not need VideoVAE again. Legacy clips without
    that metadata may require a one-time video seam decode to recover the exact
    shift.
    """
    if audio_vae is None:
        raise ValueError("H3 Final Decode: audio_vae is required to build the audio cache.")

    data_path = Path(data_path)
    manifest_path = Path(manifest_path)
    full_segments = [dict(x) for x in manifest.get("segments", [])]
    target = len(full_segments) if count is None else max(0, min(int(count), len(full_segments)))
    if target <= 0:
        return manifest, []

    audio_path = _decoded_audio_cache_path(data_path)
    _ensure_audio_cache_file(audio_path)
    changed = False

    with open(audio_path, "ab", buffering=0) as acf:
        for i in range(target):
            desc = dict(full_segments[i])
            cached = _load_cached_decoded_audio(data_path, desc)
            if cached is not None:
                del cached
                continue

            if i == 0:
                seam_shift = 0
            elif "decoded_seam_shift" in desc:
                seam_shift = int(desc.get("decoded_seam_shift", 0) or 0)
            else:
                # Compatibility for old caches created before per-clip seam
                # shifts were persisted. Repair this clip only; never replay the
                # complete project through VideoVAE.
                _LOG.info(
                    "H3 incremental cache repair: recovering seam shift for Ref2VA clip %d only",
                    i + 1,
                )
                video, seam_shift = _render_one_final_video_segment(
                    data_path, full_segments, i, vae
                )
                del video
                desc["decoded_seam_shift"] = int(seam_shift)

            audio = _render_one_final_audio_segment(
                data_path,
                full_segments,
                i,
                audio_vae,
                float(fps),
                int(seam_shift),
                progress=progress,
            )
            desc["decoded_audio"] = _decoded_audio_meta_from_waveform(acf, audio)
            full_segments[i] = desc
            changed = True
            del audio

        if changed:
            acf.flush()
            os.fsync(acf.fileno())

    if changed:
        manifest = dict(manifest)
        manifest["segments"] = full_segments
        manifest["build"] = BUILD
        manifest["updated_at"] = time.time()
        _write_json_atomic(manifest_path, manifest)
    return manifest, [dict(x) for x in full_segments[:target]]

def _sync_committed_preview(
    data_path,
    manifest_path,
    manifest,
    target_count,
    vae,
    audio_vae,
    fps,
    ffmpeg,
    token,
):
    target = max(0, int(target_count))
    segments = [dict(x) for x in manifest.get("segments", [])]
    committed_path = _decoded_preview_cache_path(data_path)
    committed_video_path = _decoded_preview_video_cache_path(data_path)
    current_count = int(manifest.get("preview_committed_count", 0))
    current_audio_mode = str(manifest.get("preview_audio_mode", ""))

    if target <= 0:
        for p in (committed_path, committed_video_path):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        updated = dict(manifest)
        updated["preview_committed_count"] = 0
        updated.pop("preview_audio_mode", None)
        updated["build"] = BUILD
        updated["updated_at"] = time.time()
        _write_json_atomic(manifest_path, updated)
        return updated, committed_path, committed_video_path

    # Both persistent files are needed: the normal muxed preview for immediate
    # display, and a video-only prefix so future candidates can be appended
    # without any AAC/edit-list timestamps taking part in the video join.
    if (
        current_count == target
        and current_audio_mode == PREVIEW_AUDIO_MODE
        and committed_path.exists()
        and committed_video_path.exists()
    ):
        return manifest, committed_path, committed_video_path

    rebuild = (
        current_audio_mode != PREVIEW_AUDIO_MODE
        or current_count <= 0
        or current_count > target
        or not committed_video_path.exists()
    )
    source_meta = _source_meta(manifest)
    source_preview_path = (
        _ensure_source_preview_video(data_path, manifest, ffmpeg, token)
        if source_meta is not None
        else None
    )
    start_i = 0 if rebuild else current_count
    if rebuild:
        video_inputs = [source_preview_path] if source_preview_path is not None else []
    else:
        video_inputs = [committed_video_path]
    temp_segments = []
    root = _ensure_cache_root()
    joined_video_tmp = committed_video_path.with_name(
        committed_video_path.stem + f"_{token}.tmp.mp4"
    )
    committed_tmp = committed_path.with_name(
        committed_path.stem + f"_{token}.tmp.mp4"
    )
    raw_audio = root / f"_{token}_commit_audio.f32le"
    video_log = root / f"_{token}_commit_video.log"
    mux_log = root / f"_{token}_commit_mux.log"

    try:
        for i in range(start_i, target):
            desc = segments[i]
            segment_tmp = root / f"_{token}_commit_{i:04d}.mp4"
            blob = desc.get("decoded_mp4_blob")
            if blob is not None:
                _copy_blob_to_file(data_path, blob, segment_tmp)
            else:
                # Full Batch does not need to keep duplicate per-clip decoded
                # video files. When entering Clip by Clip, bootstrap only the
                # required video prefix from latent cache. Decoded audio is
                # already present in the primary per-clip audio cache and is
                # never decoded again here.
                if _load_cached_decoded_audio(data_path, desc) is None:
                    raise RuntimeError(
                        "H3 progressive preview: decoded audio cache is missing."
                    )
                _LOG.info(
                    "H3 incremental cache repair: decoding missing Ref2VA clip %d only",
                    i + 1,
                )
                video, _ = _render_one_final_video_segment(
                    data_path,
                    segments,
                    i,
                    vae,
                )
                _encode_corrected_segment_video_mp4(
                    ffmpeg,
                    video,
                    fps,
                    segment_tmp,
                    f"{token}_bootstrap_{i}",
                )
                del video

            video_inputs.append(segment_tmp)
            temp_segments.append(segment_tmp)

        _concat_mp4_video_stream_copy(
            ffmpeg,
            video_inputs,
            joined_video_tmp,
            video_log,
        )

        sr, channels, _ = _write_preview_pcm_audio(
            ffmpeg,
            data_path,
            segments,
            target,
            fps,
            raw_audio,
            f"{token}_commit_pcm",
            source_meta=source_meta,
        )
        _mux_final(
            ffmpeg,
            joined_video_tmp,
            raw_audio,
            committed_tmp,
            sr,
            channels,
            "H.264",
            "192k",
            mux_log,
        )

        os.replace(joined_video_tmp, committed_video_path)
        os.replace(committed_tmp, committed_path)
    finally:
        for p in temp_segments:
            try:
                if Path(p).exists():
                    Path(p).unlink()
            except OSError:
                pass
        for p in (joined_video_tmp, committed_tmp, raw_audio, video_log, mux_log):
            try:
                if Path(p).exists():
                    Path(p).unlink()
            except OSError:
                pass

    updated = dict(manifest)
    updated["preview_committed_count"] = target
    updated["preview_audio_mode"] = PREVIEW_AUDIO_MODE
    updated["build"] = BUILD
    updated["updated_at"] = time.time()
    _write_json_atomic(manifest_path, updated)
    return updated, committed_path, committed_video_path



def _export_live_candidate_preview(
    data_path,
    manifest_path,
    manifest,
    segments,
    vae,
    audio_vae,
    fps,
    ffmpeg,
    unique_id,
    progress=None,
    export_profile=None,
):
    segments = [dict(x) for x in segments]
    if not segments:
        raise ValueError("H3 progressive preview: empty chain.")

    validated_count = _validated_prefix_count(segments)
    token = f"v125_{_safe_name(unique_id)}_{uuid.uuid4().hex[:8]}"
    preview_path = None
    root = _ensure_cache_root()

    # Upgrade v14.42 lossless cached PCM once. This changes only small gain
    # metadata in the manifest; latents and validation states stay untouched.
    manifest = _upgrade_cached_audio_gain_chain(
        data_path, manifest_path, manifest, audio_vae, fps
    )
    segments = [dict(x) for x in manifest.get("segments", [])]

    # Commit already validated clips into ONE persistent full preview cache.
    manifest, committed_path, committed_video_path = _sync_committed_preview(
        data_path,
        manifest_path,
        manifest,
        validated_count,
        vae,
        audio_vae,
        fps,
        ffmpeg,
        token,
    )
    segments = [dict(x) for x in manifest.get("segments", [])]

    # Everything currently present is validated: show cache directly.
    if validated_count >= len(segments):
        if not committed_path.exists():
            raise RuntimeError(
                "H3 progressive preview: validated preview cache is missing."
            )
        preview_path = _reserve_preview_temp_path(unique_id)
        try:
            os.link(committed_path, preview_path)
        except Exception:
            shutil.copy2(committed_path, preview_path)

        # The Final Decode node has no tensor outputs. Once every clip is
        # validated the complete committed preview is already authoritative, so
        # decoding the last clip/pair merely to manufacture an unused last_frame
        # would waste a full VideoVAE pass and several GB of temporary RGB memory.
        source_meta = _source_meta(manifest)
        return (
            preview_path,
            int(manifest.get("final_frame_count", 0)) + _source_frame_count(source_meta),
            0,
            None,
            "committed_full_cache",
        )

    candidate_index = validated_count
    if candidate_index != len(segments) - 1:
        raise RuntimeError(
            "H3 progressive preview expects one unvalidated tail candidate."
        )

    # Normal VAE cost:
    #   clip 1 alone, otherwise ONLY previous + current pair.
    # Decode/correct video first, encode it immediately, then release the
    # VideoVAE pair storage BEFORE AudioVAE starts. This prevents the two large
    # native workloads from
    # overlapping in Clip by Clip mode.
    current_video, seam_shift = _render_one_final_video_segment(
        data_path,
        segments,
        candidate_index,
        vae,
        progress=progress,
    )

    candidate_mp4 = root / f"_{token}_candidate.mp4"

    try:
        _encode_corrected_segment_video_mp4(
            ffmpeg,
            current_video,
            fps,
            candidate_mp4,
            token,
        )

        # Clip-by-Clip must leave behind the same exact-final sidecar that a
        # Full Batch would create. Encode it NOW from the already resident RGB
        # tensor, before releasing VideoVAE output. Switching a validated prefix
        # to Full Batch can then reuse those clips with zero VideoVAE work.
        if export_profile is not None:
            adjustment = _normalize_color_adjustment(
                segments[candidate_index].get("color_adjustment")
            )
            manifest, _final_path, _decoded_now = _ensure_ref2va_final_segment_cache(
                data_path,
                manifest_path,
                manifest,
                candidate_index,
                vae,
                float(fps),
                ffmpeg,
                export_profile,
                progress=None,
                decoded_video=current_video,
                color_adjustment=adjustment,
            )
            segments = [dict(x) for x in manifest.get("segments", [])]

        del current_video

        current_audio = _render_one_final_audio_segment(
            data_path,
            segments,
            candidate_index,
            audio_vae,
            fps,
            int(seam_shift),
            progress=progress,
        )

        # Save candidate's already decoded/corrected render in .h3cache.
        manifest, _ = _cache_candidate_render(
            data_path,
            manifest_path,
            manifest,
            candidate_index,
            candidate_mp4,
            current_audio,
            seam_shift=int(seam_shift),
        )

        preview_path = _reserve_preview_temp_path(unique_id)

        # FULL VIDEO preview: stream-copy only the H.264 video.  Audio is
        # rebuilt from lossless per-clip PCM and encoded ONCE for the complete
        # preview, so AAC priming/padding can never sit on an internal seam.
        source_meta = _source_meta(manifest)
        if committed_video_path.exists() and validated_count > 0:
            video_inputs = [committed_video_path, candidate_mp4]
        else:
            source_preview_path = (
                _ensure_source_preview_video(data_path, manifest, ffmpeg, token)
                if source_meta is not None
                else None
            )
            video_inputs = ([source_preview_path] if source_preview_path is not None else []) + [candidate_mp4]
        segments = [dict(x) for x in manifest.get("segments", [])]
        _assemble_progressive_preview(
            ffmpeg,
            video_inputs,
            data_path,
            segments,
            len(segments),
            fps,
            preview_path,
            f"{token}_candidate_full",
            source_meta=source_meta,
        )

        total_frames = int(manifest.get("final_frame_count", 0)) + _source_frame_count(source_meta)

        _LOG.info(
            "H3 v12.5 FULL preview: cached validated clips=%d, candidate=%d, "
            "shift=%d; VAE decoded only %s",
            validated_count,
            candidate_index + 1,
            int(seam_shift),
            (
                "clip 1"
                if candidate_index == 0
                else f"pair {candidate_index}->{candidate_index + 1}"
            ),
        )

        return (
            preview_path,
            total_frames,
            int(seam_shift),
            None if candidate_index == 0 else int(candidate_index),
            "full_cached_prefix_plus_candidate",
        )

    finally:
        for p in (candidate_mp4,):
            try:
                if Path(p).exists():
                    Path(p).unlink()
            except Exception:
                pass



def _restore_cached_preview_without_decode(owner_id, final_id, generation_mode="ref2va", motion_context=True):
    """
    Rebuild the current full preview using ONLY already cached decoded MP4 blobs.

    This is used when ComfyUI starts and the workflow is restored. No sampler,
    video VAE or audio VAE is executed. The cache owner is derived from the
    upstream MiniMax H3 Extender node id.
    """
    owner = _safe_name(owner_id)
    final = _safe_name(final_id)

    requested_mode = _extender_runtime_mode(generation_mode, motion_context)
    cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
    data_path, manifest_path = _chain_paths(cache_owner)
    if not data_path.exists() or not manifest_path.exists():
        return None

    manifest = _load_manifest_from_paths(data_path, manifest_path)
    if manifest is None:
        return None

    cached_sequence = str(manifest.get("sequence_mode") or "ref2va").lower()
    cached_mode = (
        "fl2va" if cached_sequence == "fl2va"
        else ("ref2va_independent" if cached_sequence == "ref2va_independent" else "ref2va")
    )
    if cached_mode != requested_mode:
        _LOG.warning(
            "H3 restore preview refused mode mismatch: requested=%s cached=%s owner=%s",
            requested_mode, cached_mode, owner_id,
        )
        return None

    segments = [dict(x) for x in manifest.get("segments", [])]
    if not segments:
        return None
    project_total_clips = int(manifest.get("batch_total_clips", len(segments)) or len(segments))

    # A cooperative Full Batch stop owns an immutable preview snapshot.  FL2VA
    # may still have older cached plans after that prefix, so startup/project
    # restore must publish exactly the prefix decoded at Stop rather than
    # silently rebuilding a longer preview from unrelated old plan caches.
    interrupted_snapshot = bool(manifest.get("batch_interrupted", False))
    if interrupted_snapshot:
        snapshot_count = int(manifest.get("batch_snapshot_count", len(segments)) or 0)
        snapshot_count = max(1, min(len(segments), snapshot_count))
        segments = segments[:snapshot_count]

    preview_path = None
    committed_path = _decoded_preview_cache_path(data_path)
    committed_video_path = _decoded_preview_video_cache_path(data_path)
    committed_count = int(manifest.get("preview_committed_count", 0))
    source_meta = _source_meta(manifest)

    # Fastest path: the persistent committed preview already contains every
    # cached clip. Just republish it to ComfyUI temp for /view.
    if (
        committed_count >= len(segments)
        and committed_path.exists()
        and str(manifest.get("preview_audio_mode", "")) == PREVIEW_AUDIO_MODE
    ):
        preview_path = _reserve_preview_temp_path(final_id)
        try:
            os.link(committed_path, preview_path)
        except Exception:
            shutil.copy2(committed_path, preview_path)

        return {
            "path": preview_path,
            "clip_count": int(len(segments)),
            "frame_count": int(_final_frame_count(segments)) + _source_frame_count(source_meta),
            "fps": float(manifest.get("fps", FPS)),
            "cache_mode": "committed_preview",
            "interrupted": bool(interrupted_snapshot),
            "project_total_clips": int(project_total_clips),
        }

    # Otherwise rebuild the full current preview from the per-clip decoded video
    # blobs plus cached PCM from the primary decoded-audio cache. Video is stream-copied
    # and audio gets one cheap AAC encode; no VAE/sampler runs on application load.
    # It remains available even if the last clip was only a candidate when the
    # application was closed.
    root = _ensure_cache_root()
    token = f"restore_{final}_{uuid.uuid4().hex[:8]}"
    segment_files = []
    temp_preview = root / f"_{token}.mp4"

    try:
        video_inputs = []
        start_i = 0
        if (
            committed_count > 0
            and committed_count < len(segments)
            and committed_video_path.exists()
        ):
            video_inputs.append(committed_video_path)
            start_i = committed_count
        elif source_meta is not None:
            source_preview_path = _ensure_source_preview_video(
                data_path, manifest, _find_ffmpeg(), token
            )
            video_inputs.append(source_preview_path)

        for i in range(start_i, len(segments)):
            desc = segments[i]
            blob = desc.get("decoded_mp4_blob")
            if blob is None:
                # Old cache created before decoded candidate blobs existed:
                # restoring it would require a VAE decode, which must never
                # happen automatically just by opening ComfyUI.
                return None

            segment_path = root / f"_{token}_{i:04d}.mp4"
            _copy_blob_to_file(data_path, blob, segment_path)
            segment_files.append(segment_path)
            video_inputs.append(segment_path)

        ffmpeg = _find_ffmpeg()
        _assemble_progressive_preview(
            ffmpeg,
            video_inputs,
            data_path,
            segments,
            len(segments),
            float(manifest.get("fps", FPS)),
            temp_preview,
            token,
            source_meta=source_meta,
        )

        preview_path = _reserve_preview_temp_path(final_id)
        shutil.move(temp_preview, preview_path)

        return {
            "path": preview_path,
            "clip_count": int(len(segments)),
            "frame_count": int(_final_frame_count(segments)) + _source_frame_count(source_meta),
            "fps": float(manifest.get("fps", FPS)),
            "cache_mode": "decoded_blobs",
            "interrupted": bool(interrupted_snapshot),
            "project_total_clips": int(project_total_clips),
        }
    finally:
        for tmp in segment_files:
            try:
                if Path(tmp).exists():
                    Path(tmp).unlink()
            except OSError:
                pass
        for tmp in (temp_preview,):
            try:
                if Path(tmp).exists():
                    Path(tmp).unlink()
            except OSError:
                pass


if web is not None and PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    @PromptServer.instance.routes.post("/h3_extender/full_batch_interrupt")
    async def h3_extender_full_batch_interrupt(request):
        """Request a cooperative stop after the currently rendering clip."""
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            generation_mode = str(body.get("generation_mode") or "ref2va").lower()
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)
            request_full_batch_interrupt(owner_id, generation_mode)
            return web.json_response({"ok": True, "pending": True})
        except Exception as exc:
            _LOG.exception("H3 full-batch interrupt request failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.post("/h3_extender/bootstrap_ref2va_motion_cache")
    async def h3_extender_bootstrap_ref2va_motion_cache(request):
        """Clone already-rendered Ref2VA cache when switching Motion ON/OFF."""
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            generation_mode = str(body.get("generation_mode") or "ref2va").lower().strip()
            source_motion = _request_bool(body.get("source_motion_context"), True)
            target_motion = _request_bool(body.get("target_motion_context"), True)
            clip_entries = body.get("clips") or []
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)
            if generation_mode != "ref2va":
                return web.json_response({"ok": True, "bootstrapped": False, "found": False, "reason": "unsupported_mode"})
            if bool(source_motion) == bool(target_motion):
                return web.json_response({"ok": True, "bootstrapped": False, "found": False, "reason": "same_mode"})

            source_owner = _extender_cache_owner_id(owner_id, "ref2va", source_motion)
            target_owner = _extender_cache_owner_id(owner_id, "ref2va", target_motion)
            source_data, source_manifest_path = _chain_paths(source_owner)
            target_data, target_manifest_path = _chain_paths(target_owner)

            # ON -> OFF is a one-way handoff of the CURRENT causal timeline.
            # Any older independent cache belongs to a previous OFF branch and
            # must not be resurrected.  Let _replace_cache_transaction() replace
            # it transactionally after the source cache has been validated.
            replace_existing_target = bool(source_motion) and not bool(target_motion)
            if (
                target_data.exists()
                and target_manifest_path.exists()
                and not replace_existing_target
            ):
                return web.json_response({"ok": True, "bootstrapped": False, "found": True, "reason": "target_exists"})
            if not source_data.exists() or not source_manifest_path.exists():
                return web.json_response({"ok": True, "bootstrapped": False, "found": False, "reason": "source_missing"})

            source_manifest = _load_manifest_from_paths(source_data, source_manifest_path)
            if source_manifest is None:
                return web.json_response({"ok": True, "bootstrapped": False, "found": False, "reason": "source_invalid"})

            normalized_manifest = _bootstrap_ref2va_manifest(
                source_manifest,
                "ref2va" if target_motion else "ref2va_independent",
                clip_entries,
            )

            token = uuid.uuid4().hex[:10]
            staged_manifest = source_manifest_path.with_name(source_manifest_path.name + f".bootstrap_manifest_{token}.tmp")
            _write_json_atomic(staged_manifest, normalized_manifest)
            staged_data = _copy_path_to_temp(source_data, suffix=".tmp")
            staged_preview = _copy_path_to_temp(_decoded_preview_cache_path(source_data), suffix=".tmp")
            staged_audio = _copy_path_to_temp(_decoded_audio_cache_path(source_data), suffix=".tmp")
            staged_final_dir = None
            if source_motion and not target_motion:
                # Motion ON -> OFF needs a layout conversion, not a raw folder
                # copy: causal caches are positional/embedded while independent
                # Ref2VA looks them up by stable clip ID.
                staged_final_dir = _bootstrap_ref2va_motion_on_to_independent_video_dir(
                    source_data, normalized_manifest
                )
                # The helper may add random-access-only final cache metadata.
                _write_json_atomic(staged_manifest, normalized_manifest)
            else:
                for candidate in (source_data.with_suffix(".final.video"), source_data.with_suffix(".fl2va.video")):
                    if candidate.exists():
                        staged_final_dir = _copy_path_to_temp(candidate, suffix=".tmp")
                        break

            from .extender import _replace_cache_transaction
            _replace_cache_transaction(
                owner_id,
                staged_data,
                staged_manifest,
                staged_preview,
                staged_audio,
                staged_final_dir,
                generation_mode="ref2va",
                motion_context=target_motion,
            )
            if staged_final_dir is not None:
                shutil.rmtree(staged_final_dir, ignore_errors=True)
            validated_count = (
                _validated_prefix_count(normalized_manifest.get("segments", []))
                if target_motion
                else sum(bool(x.get("validated", False)) for x in normalized_manifest.get("segments", []))
            )
            return web.json_response({
                "ok": True,
                "bootstrapped": True,
                "found": True,
                "cached_count": int(len(normalized_manifest.get("segments", []))),
                "validated_count": int(validated_count),
            })
        except Exception as exc:
            _LOG.exception("H3 Ref2VA motion-toggle cache bootstrap failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.post("/h3_extender/local_ref_invalidate")
    async def h3_extender_local_ref_invalidate(request):
        """Persist validation state changes that must survive cache restore.

        Local refs still use this route to invalidate clips. Both Ref2VA modes
        also use it for explicit manual Validated on/off changes because their
        disk manifests are authoritative after a browser refresh. FL2VA persists
        the same manual state and propagates invalidation only through explicit
        Previous-linked followers.
        """
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            generation_mode = str(body.get("generation_mode") or "ref2va").lower()
            motion_context = _request_bool(body.get("motion_context"), True)
            runtime_mode = _extender_runtime_mode(generation_mode, motion_context)
            clip_index = int(body.get("clip_index", -1))
            clip_id = str(body.get("clip_id") or "").strip()
            requested_validated = _request_bool(body.get("validated"), False)
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)

            cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
            data_path, manifest_path = _chain_paths(cache_owner)
            manifest = _load_manifest_from_paths(data_path, manifest_path)
            if manifest is None:
                # No generated cache yet: clips_json is the only persistence
                # source, so there is nothing on disk to invalidate.
                return web.json_response({"ok": True, "found": False})

            segments = [dict(x) for x in manifest.get("segments", [])]
            if runtime_mode == "ref2va_independent":
                target = None
                if clip_id:
                    target = next((x for x in segments if str(x.get("clip_id") or "") == clip_id), None)
                elif 0 <= clip_index < len(segments):
                    target = segments[clip_index]
                if target is not None:
                    target["validated"] = bool(requested_validated)
            elif runtime_mode == "fl2va":
                # FL2VA validation is random-access except for explicit Previous
                # dependencies. Persist the exact manual checkbox state. When an
                # upstream plan is invalidated, only the consecutive Previous
                # followers reported by the current UI state are invalidated too;
                # the first manual follower remains independent. Consuming
                # COMPUTED here prevents an interrupted checkpoint from silently
                # resurrecting after an explicit manual validation change.
                target = None
                if clip_id:
                    target = next(
                        (x for x in segments if str(x.get("clip_id") or "") == clip_id),
                        None,
                    )
                elif 0 <= clip_index < len(segments):
                    target = segments[clip_index]
                if target is not None:
                    if requested_validated:
                        target["validated"] = True
                        target.pop("computed", None)
                    else:
                        invalidate_ids = {str(target.get("clip_id") or "")}
                        invalidate_ids.update(
                            str(x) for x in (body.get("dependent_clip_ids") or []) if str(x)
                        )
                        for desc in segments:
                            if str(desc.get("clip_id") or "") in invalidate_ids:
                                desc["validated"] = False
                                desc.pop("computed", None)
            else:
                # Ref2VA Motion ON is causal: validation is a contiguous prefix.
                # Manual unvalidation clears the selected clip and everything
                # after it. Manual validation may only extend the existing
                # validated prefix by the selected cached segment.
                if clip_index < 0:
                    return web.json_response({"ok": False, "error": "Invalid clip index."}, status=400)
                if clip_index >= len(segments):
                    # Recovery path for a stale workflow validation flag after the
                    # physical cache was removed. There is nothing on disk to
                    # invalidate, so allow manual unvalidation to clear the UI
                    # state. Validation still requires a real cached segment.
                    if not requested_validated:
                        return web.json_response({"ok": True, "found": False})
                    return web.json_response({"ok": False, "error": "Invalid clip index."}, status=400)
                if requested_validated:
                    if any(not bool(segments[i].get("validated", False)) for i in range(clip_index)):
                        return web.json_response({
                            "ok": False,
                            "error": "Ref2VA Motion Context validation must remain a contiguous prefix.",
                        }, status=400)
                    segments[clip_index]["validated"] = True
                    # Validating an interrupted Full-Batch candidate commits that
                    # exact clip. Its transient COMPUTED checkpoint must not stay
                    # hidden under Validated and reappear after a later unvalidate.
                    segments[clip_index].pop("computed", None)
                    # Never allow a stale true flag beyond the first open clip.
                    open_prefix = False
                    for i, desc in enumerate(segments):
                        if open_prefix:
                            desc["validated"] = False
                        elif not bool(desc.get("validated", False)):
                            open_prefix = True
                else:
                    for i in range(clip_index, len(segments)):
                        segments[i]["validated"] = False
                        # Motion Context is causal. Once clip N is explicitly
                        # invalidated, no interrupted checkpoint at N or later is
                        # reusable/truthful anymore, even though its cache files
                        # may remain on disk for preview/history purposes.
                        segments[i].pop("computed", None)

            manifest = dict(manifest)
            manifest["segments"] = segments
            manifest["updated_at"] = time.time()
            _write_json_atomic(manifest_path, manifest)
            return web.json_response({
                "ok": True,
                "found": True,
                "validated_count": int(
                    sum(bool(x.get("validated", False)) for x in segments)
                    if runtime_mode in {"fl2va", "ref2va_independent"}
                    else _validated_prefix_count(segments)
                ),
            })
        except Exception as exc:
            _LOG.exception("H3 validation persistence failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.post("/h3_extender/discard_computed")
    async def h3_extender_discard_computed(request):
        """Discard one resumable Full-Batch checkpoint without touching preview.

        Ref2VA is causal, so discarding clip N truncates N and every following
        cached clip. FL2VA is random-access except for explicit Previous links:
        discarding a plan immediately discards each consecutive cached follower
        whose First frame depends on the preceding plan. This keeps COMPUTED UI
        state truthful before the next execution instead of invalidating a hidden
        dependency only after its predecessor has been rerendered.
        """
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            generation_mode = str(body.get("generation_mode") or "ref2va").lower()
            motion_context = _request_bool(body.get("motion_context"), True)
            runtime_mode = _extender_runtime_mode(generation_mode, motion_context)
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)

            if runtime_mode == "ref2va_independent":
                clip_id = str(body.get("clip_id") or "").strip()
                clip_ids = [str(x) for x in (body.get("clip_ids") or []) if str(x)]
                if not clip_id or not clip_ids:
                    return web.json_response({"ok": False, "error": "Missing independent Ref2VA clip id/order."}, status=400)
                from .ref2va_independent import cache_owner_id, drop_cached_ids
                cache_owner = cache_owner_id(owner_id)
                data_path, manifest_path = _chain_paths(cache_owner)
                manifest = _load_manifest_from_paths(data_path, manifest_path)
                if manifest is None:
                    return web.json_response({"ok": False, "error": "No independent Ref2VA cache found."}, status=404)
                target = next(
                    (dict(x) for x in manifest.get("segments", []) if str(x.get("clip_id") or "") == clip_id),
                    None,
                )
                if target is None or not bool(target.get("computed", False)) or bool(target.get("validated", False)):
                    return web.json_response({"ok": False, "error": "This independent Ref2VA clip is not a discardable computed checkpoint."}, status=400)
                data_path, manifest_path, manifest = drop_cached_ids(
                    owner_id, float(manifest.get("fps", FPS)), clip_ids, [clip_id], preserve_preview=True
                )
                segments = [dict(x) for x in manifest.get("segments", [])]
                validated_clip_ids = [
                    str(x.get("clip_id")) for x in segments
                    if str(x.get("clip_id") or "") and bool(x.get("validated", False))
                ]
                computed_clip_ids = [
                    str(x.get("clip_id")) for x in segments
                    if str(x.get("clip_id") or "") and bool(x.get("computed", False)) and not bool(x.get("validated", False))
                ]
                return web.json_response({
                    "ok": True,
                    "generation_mode": "ref2va",
                    "motion_context": False,
                    "cached_count": len(segments),
                    "validated_count": len(validated_clip_ids),
                    "cached_clip_ids": [str(x.get("clip_id")) for x in segments if str(x.get("clip_id") or "")],
                    "validated_clip_ids": validated_clip_ids,
                    "computed_clip_ids": computed_clip_ids,
                    "computed_indices": [],
                    "discarded_clip_ids": [clip_id],
                    "checkpoint_active": bool(manifest.get("batch_in_progress", False) or manifest.get("batch_interrupted", False)),
                    "checkpoint_interrupted": bool(manifest.get("batch_interrupted", False)),
                    "checkpoint_snapshot_count": int(manifest.get("batch_snapshot_count", 0) or 0),
                })

            if runtime_mode == "fl2va":
                clip_id = str(body.get("clip_id") or "").strip()
                clip_ids = [str(x) for x in (body.get("clip_ids") or []) if str(x)]
                if not clip_id or not clip_ids:
                    return web.json_response({"ok": False, "error": "Missing FL2VA clip id/order."}, status=400)
                from .fl2va_engine import cache_owner_id, drop_fl2va_cached_ids
                cache_owner = cache_owner_id(owner_id)
                data_path, manifest_path = _chain_paths(cache_owner)
                manifest = _load_manifest_from_paths(data_path, manifest_path)
                if manifest is None:
                    return web.json_response({"ok": False, "error": "No FL2VA cache found."}, status=404)
                target = next(
                    (dict(x) for x in manifest.get("segments", []) if str(x.get("clip_id") or "") == clip_id),
                    None,
                )
                if target is None or not bool(target.get("computed", False)) or bool(target.get("validated", False)):
                    return web.json_response({"ok": False, "error": "This FL2VA clip is not a discardable computed checkpoint."}, status=400)
                # FL2VA plans are independent unless a follower explicitly
                # starts from Previous. If clip N is going to change, every
                # consecutive cached Previous-linked follower already has stale
                # conditioning and must stop advertising itself as COMPUTED now,
                # not only after N has been rerendered.
                segments_before = [dict(x) for x in manifest.get("segments", [])]
                by_id = {
                    str(x.get("clip_id") or ""): x
                    for x in segments_before
                    if str(x.get("clip_id") or "")
                }
                drop_ids = [clip_id]
                try:
                    start_pos = clip_ids.index(clip_id)
                except ValueError:
                    start_pos = -1
                previous_id = clip_id
                if start_pos >= 0:
                    for follower_id in clip_ids[start_pos + 1:]:
                        follower = by_id.get(str(follower_id))
                        if follower is None:
                            break
                        if (
                            str(follower.get("first_source") or "manual") == "previous_clip"
                            and str(follower.get("previous_clip_id") or "") == str(previous_id)
                        ):
                            drop_ids.append(str(follower_id))
                            previous_id = str(follower_id)
                            continue
                        break

                data_path, manifest_path, manifest = drop_fl2va_cached_ids(
                    owner_id, float(manifest.get("fps", FPS)), clip_ids, drop_ids,
                    preserve_preview=True,
                )
                segments = [dict(x) for x in manifest.get("segments", [])]
                computed_clip_ids = [
                    str(x.get("clip_id")) for x in segments
                    if str(x.get("clip_id") or "") and bool(x.get("computed", False)) and not bool(x.get("validated", False))
                ]
                validated_clip_ids = [
                    str(x.get("clip_id")) for x in segments
                    if str(x.get("clip_id") or "") and bool(x.get("validated", False))
                ]
                return web.json_response({
                    "ok": True,
                    "generation_mode": "fl2va",
                    "cached_count": len(segments),
                    "validated_count": len(validated_clip_ids),
                    "cached_clip_ids": [str(x.get("clip_id")) for x in segments if str(x.get("clip_id") or "")],
                    "validated_clip_ids": validated_clip_ids,
                    "computed_clip_ids": computed_clip_ids,
                    "computed_indices": [],
                    "discarded_clip_ids": [str(x) for x in drop_ids],
                    "checkpoint_active": bool(manifest.get("batch_in_progress", False) or manifest.get("batch_interrupted", False)),
                    "checkpoint_interrupted": bool(manifest.get("batch_interrupted", False)),
                    "checkpoint_snapshot_count": int(manifest.get("batch_snapshot_count", 0) or 0),
                })

            # Ref2VA: physical cache is a causal prefix.
            idx = int(body.get("clip_index"))
            cache_owner = f"extender_{_safe_name(owner_id)}"
            data_path, manifest_path = _chain_paths(cache_owner)
            manifest = _load_manifest_from_paths(data_path, manifest_path)
            if manifest is None:
                return web.json_response({"ok": False, "error": "No Ref2VA cache found."}, status=404)
            segments = [dict(x) for x in manifest.get("segments", [])]
            if idx < 0 or idx >= len(segments):
                return web.json_response({"ok": False, "error": "This clip is not cached."}, status=400)
            target = segments[idx]
            if not bool(target.get("computed", False)) or bool(target.get("validated", False)):
                return web.json_response({"ok": False, "error": "This Ref2VA clip is not a discardable computed checkpoint."}, status=400)
            manifest = _truncate_chain(data_path, manifest_path, manifest, idx)
            segments = [dict(x) for x in manifest.get("segments", [])]
            validated_count = _validated_prefix_count(segments)
            computed_indices = [
                i for i, x in enumerate(segments)
                if bool(x.get("computed", False)) and not bool(x.get("validated", False))
            ]
            return web.json_response({
                "ok": True,
                "generation_mode": "ref2va",
                "cached_count": len(segments),
                "validated_count": int(validated_count),
                "cached_clip_ids": [],
                "validated_clip_ids": [],
                "computed_clip_ids": [],
                "computed_indices": computed_indices,
                "checkpoint_active": bool(manifest.get("batch_in_progress", False) or manifest.get("batch_interrupted", False)),
                "checkpoint_interrupted": bool(manifest.get("batch_interrupted", False)),
                "checkpoint_snapshot_count": int(manifest.get("batch_snapshot_count", 0) or 0),
            })
        except Exception as exc:
            _LOG.exception("H3 discard computed checkpoint failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.get("/h3_extender/color_editor_info")
    async def h3_extender_color_editor_info(request):
        owner_id = request.query.get("owner_id", "")
        final_id = request.query.get("final_id", "")
        clip_index = request.query.get("clip_index", "")
        if not owner_id or not final_id or clip_index == "":
            return web.json_response({"ok": False, "error": "Missing owner/final/clip id."}, status=400)
        try:
            idx = int(clip_index)
            generation_mode = str(request.query.get("mode") or "ref2va").lower()
            motion_context = _request_bool(request.query.get("motion_context"), True)
            runtime_mode = _extender_runtime_mode(generation_mode, motion_context)
            clip_id = str(request.query.get("clip_id") or "").strip()
            cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
            data_path, manifest_path = _chain_paths(cache_owner)
            manifest = _load_manifest_from_paths(data_path, manifest_path)
            if manifest is None:
                return web.json_response({"ok": False, "error": "No cached H3 sequence found."}, status=404)
            segments = [dict(x) for x in manifest.get("segments", [])]
            if runtime_mode in {"fl2va", "ref2va_independent"} and clip_id:
                idx = next((i for i, x in enumerate(segments) if str(x.get("clip_id") or "") == clip_id), -1)
            if idx < 0 or idx >= len(segments):
                return web.json_response({"ok": False, "error": "This clip has not been rendered yet."}, status=400)
            preview_path = _latest_preview_temp_path(final_id)
            if preview_path is None or not preview_path.exists():
                return web.json_response({
                    "ok": False,
                    "error": "No decoded preview is available yet. Run Final Decode/Preview once first.",
                }, status=404)
            timeline = _color_timeline(segments, float(manifest.get("fps", FPS)))
            return web.json_response({
                "ok": True,
                "video": _comfy_media_item(preview_path, float(manifest.get("fps", FPS)), "temp"),
                "timeline": timeline,
                "clip_index": idx,
                "total_clips": len(segments),
            })
        except Exception as exc:
            _LOG.exception("H3 color editor info failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.post("/h3_extender/color_adjust")
    async def h3_extender_color_adjust(request):
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "")
            idx = int(body.get("clip_index"))
            if not owner_id:
                return web.json_response({"ok": False, "error": "Missing owner id."}, status=400)
            generation_mode = str(body.get("generation_mode") or "ref2va").lower()
            motion_context = _request_bool(body.get("motion_context"), True)
            runtime_mode = _extender_runtime_mode(generation_mode, motion_context)
            clip_id = str(body.get("clip_id") or "").strip()
            cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
            data_path, manifest_path = _chain_paths(cache_owner)
            manifest = _load_manifest_from_paths(data_path, manifest_path)
            if manifest is None:
                return web.json_response({"ok": False, "error": "No cached H3 sequence found."}, status=404)
            segments = [dict(x) for x in manifest.get("segments", [])]
            if runtime_mode in {"fl2va", "ref2va_independent"} and clip_id:
                idx = next((i for i, x in enumerate(segments) if str(x.get("clip_id") or "") == clip_id), -1)
            if idx < 0 or idx >= len(segments):
                return web.json_response({"ok": False, "error": "This clip has not been rendered yet."}, status=400)
            adjustment = _normalize_color_adjustment(body.get("adjustment"))
            desc = dict(segments[idx])
            desc["color_adjustment"] = adjustment
            desc["final_video_dirty"] = True
            segments[idx] = desc
            manifest = dict(manifest)
            manifest["segments"] = segments
            manifest["updated_at"] = time.time()
            _write_json_atomic(manifest_path, manifest)
            timeline = _color_timeline(segments, float(manifest.get("fps", FPS)))
            return web.json_response({
                "ok": True,
                "adjustment": adjustment,
                "modified": not _color_is_neutral(adjustment),
                "timeline": timeline,
            })
        except Exception as exc:
            _LOG.exception("H3 color adjustment failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.post("/h3_extender/save_preview")
    async def h3_extender_save_preview(request):
        """Save only the currently assembled Final Decode preview to output."""
        try:
            body = await request.json()
            owner_id = str(body.get("owner_id") or "").strip()
            filename = str(body.get("filename") or "").strip()
            media_type = str(body.get("type") or "temp").strip()
            subfolder = str(body.get("subfolder") or "").strip()

            if media_type != "temp" or subfolder not in ("", "."):
                return web.json_response(
                    {"ok": False, "error": "Save Preview only accepts the Extender temp preview."},
                    status=400,
                )
            relay_preview = bool(re.fullmatch(
                r"h3_motion_preview_[A-Za-z0-9._-]+_relay_[0-2]\.mp4", filename
            ))
            if Path(filename).name != filename or not (
                relay_preview or re.fullmatch(
                    r"h3_motion_preview_[A-Za-z0-9._-]+_[0-2]\.mp4", filename
                )
            ):
                return web.json_response(
                    {"ok": False, "error": "Invalid H3 preview filename."}, status=400
                )

            source = (_preview_temp_root() / filename).resolve()
            if source.parent != _preview_temp_root().resolve():
                return web.json_response(
                    {"ok": False, "error": "Invalid H3 preview path."}, status=400
                )
            if not source.exists():
                return web.json_response(
                    {"ok": False, "error": "The currently displayed preview no longer exists."},
                    status=404,
                )

            workflow = body.get("workflow")
            prompt = body.get("prompt")
            color_timeline = None
            if owner_id and not relay_preview:
                try:
                    generation_mode = str(body.get("generation_mode") or "ref2va").lower()
                    motion_context = _request_bool(body.get("motion_context"), True)
                    cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
                    data_path, manifest_path = _chain_paths(cache_owner)
                    manifest = _load_manifest_from_paths(data_path, manifest_path)
                    if manifest is not None:
                        color_timeline = _color_timeline(
                            manifest.get("segments", []), float(manifest.get("fps", FPS))
                        )
                except Exception:
                    color_timeline = None
            output = await asyncio.to_thread(
                _save_preview_with_metadata,
                source,
                workflow,
                prompt,
                color_timeline,
            )
            return web.json_response({
                "ok": True,
                "video": _comfy_media_item(output, float(body.get("fps") or FPS), "output"),
                "filename": output.name,
            })
        except Exception as exc:
            _LOG.exception("H3 Save Preview failed")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.get("/h3_extender/cache_state")
    async def h3_extender_cache_state(request):
        """Restore Extender card cache/validation UI state without execution."""
        owner_id = request.query.get("owner_id", "")
        if not owner_id:
            return web.json_response({"found": False, "reason": "missing_id"})

        try:
            generation_mode = str(request.query.get("mode") or "ref2va").lower()
            motion_context = _request_bool(request.query.get("motion_context"), True)
            runtime_mode = _extender_runtime_mode(generation_mode, motion_context)
            cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
            data_path, manifest_path = _chain_paths(cache_owner)
            if not data_path.exists() or not manifest_path.exists():
                return web.json_response({"found": False})

            manifest = _load_manifest_from_paths(data_path, manifest_path)
            if manifest is None:
                return web.json_response({"found": False})

            segments = [dict(x) for x in manifest.get("segments", [])]
            sequence_mode = str(manifest.get("sequence_mode") or runtime_mode).lower()
            is_fl2va = sequence_mode == "fl2va"
            is_independent = sequence_mode == "ref2va_independent"
            is_random_access = is_fl2va or is_independent
            validated_count = (
                sum(bool(x.get("validated", False)) for x in segments)
                if is_random_access else _validated_prefix_count(segments)
            )
            geometry = manifest.get("geometry") if isinstance(manifest.get("geometry"), dict) else {}
            base_resolution = manifest.get("base_resolution") if isinstance(manifest.get("base_resolution"), dict) else {}
            # Refresh/UI state must report the first-pass project resolution,
            # not the physical refined/upscaled latent geometry.  The latter is
            # still kept in manifest["geometry"] for Disk Join compatibility.
            resolved_width = int(base_resolution.get("width", 0) or 0)
            resolved_height = int(base_resolution.get("height", 0) or 0)
            if resolved_width <= 0 or resolved_height <= 0:
                resolved_width = int(geometry.get("video_w", 0) or 0) * 16
                resolved_height = int(geometry.get("video_h", 0) or 0) * 16
            continuity_signatures = {}
            if is_fl2va:
                from .fl2va_engine import continuity_signatures_for_segments
                continuity_signatures = continuity_signatures_for_segments(data_path, segments)
            computed_indices = [
                i for i, x in enumerate(segments)
                if bool(x.get("computed", False)) and not bool(x.get("validated", False))
            ]
            computed_clip_ids = [
                str(x.get("clip_id")) for x in segments
                if str(x.get("clip_id") or "") and bool(x.get("computed", False)) and not bool(x.get("validated", False))
            ]
            return web.json_response({
                "found": True,
                "generation_mode": "fl2va" if is_fl2va else "ref2va",
                "motion_context": False if is_independent else True,
                "cached_count": int(len(segments)),
                "validated_count": int(validated_count),
                "cached_clip_ids": (
                    [str(x.get("clip_id")) for x in segments if str(x.get("clip_id") or "")]
                    if is_random_access
                    else [str(x) for x in list(manifest.get("extender_clip_ids") or [])[:len(segments)] if str(x)]
                ),
                "validated_clip_ids": (
                    [str(x.get("clip_id")) for x in segments if str(x.get("clip_id") or "") and bool(x.get("validated", False))]
                    if is_random_access
                    else [str(x) for x in list(manifest.get("extender_clip_ids") or [])[:int(validated_count)] if str(x)]
                ),
                "continuity_signatures": continuity_signatures,
                "computed_indices": computed_indices,
                "computed_clip_ids": computed_clip_ids,
                "checkpoint_active": bool(
                    manifest.get("batch_in_progress", False)
                    or manifest.get("batch_interrupted", False)
                ),
                "checkpoint_interrupted": bool(manifest.get("batch_interrupted", False)),
                "checkpoint_snapshot_count": int(manifest.get("batch_snapshot_count", 0) or 0),
                "frame_count": int(manifest.get("final_frame_count", 0)),
                "resolved_width": int(resolved_width),
                "resolved_height": int(resolved_height),
            })
        except Exception as exc:
            _LOG.warning("H3 restore Extender cache state failed: %s", exc)
            return web.json_response({
                "found": False,
                "reason": "restore_failed",
            })

    @PromptServer.instance.routes.get("/h3_extender/restored_preview")
    async def h3_extender_restored_preview(request):
        """
        Frontend startup helper. It exposes only the deterministic cache belonging
        to an Extender node id; it never accepts an arbitrary filesystem path.
        """
        owner_id = request.query.get("owner_id", "")
        final_id = request.query.get("final_id", "")
        if not owner_id or not final_id:
            return web.json_response({"found": False, "reason": "missing_id"})

        try:
            generation_mode = str(request.query.get("mode") or "ref2va").lower()
            motion_context = _request_bool(request.query.get("motion_context"), True)
            restored = _restore_cached_preview_without_decode(owner_id, final_id, generation_mode, motion_context)
            if restored is None:
                return web.json_response({"found": False})

            item = _comfy_media_item(
                restored["path"],
                restored["fps"],
                "temp",
            )
            cache_owner = _extender_cache_owner_id(owner_id, generation_mode, motion_context)
            data_path, manifest_path = _chain_paths(cache_owner)
            manifest = _load_manifest_from_paths(data_path, manifest_path)
            restored_segments = list(manifest.get("segments", []) if manifest else [])[:int(restored["clip_count"])]
            color_timeline = _color_timeline(
                restored_segments,
                float(manifest.get("fps", FPS)) if manifest else FPS,
            )
            # Never republish a Relay cache when the Final Decode widget is OFF.
            # Merely restoring a project must not delete anything on disk.
            relay_enabled = _request_bool(request.query.get("relay_enabled"), False)
            try:
                relay_detail = float(request.query.get("relay_detail", "50")) / 100.0
            except (TypeError, ValueError):
                relay_detail = 0.5
            face_enabled = _request_bool(request.query.get("face_refine_enabled"), False)
            face = None
            neutral_item = item
            if face_enabled:
                from .face_refine_final import current_face_cache, relay_matches_face, publish_face_preview
                face = current_face_cache(data_path, manifest)
                if face is not None:
                    try:
                        item = publish_face_preview(final_id, face[0], restored["fps"])
                        color_timeline = []
                    except Exception as exc:
                        _LOG.warning("FaceRefine: restored preview unavailable: %s", exc)
                        face = None
            relay_item = (
                _restore_relay_preview_item(
                    final_id, restored["fps"], data_path, manifest, expected_detail=relay_detail, face_source=face is not None
                )
                if relay_enabled and (not face_enabled or (face is not None and relay_matches_face(data_path, face))) else None
            )
            return web.json_response({
                "found": True,
                "video": item,
                "neutral_video": neutral_item,
                "face_refine_ready": face is not None,
                "relay_video": relay_item,
                "clip_count": restored["clip_count"],
                "frame_count": restored["frame_count"],
                "cache_mode": restored["cache_mode"],
                "interrupted": bool(restored.get("interrupted", False)),
                "project_total_clips": int(restored.get("project_total_clips", restored["clip_count"])),
                "color_timeline": color_timeline,
            })
        except Exception as exc:
            _LOG.warning("H3 restore preview on load failed: %s", exc)
            return web.json_response({
                "found": False,
                "reason": "restore_failed",
            })



def _maybe_auto_save_project(cache, output_path, final_id, settings, clip_count, frame_count):
    if not settings or not settings.get("auto_save_project", False):
        return {}
    if not isinstance(cache, dict) or cache.get("run_mode") != "full_batch" or cache.get("interrupted", False):
        return {}
    try:
        from .extender import _auto_save_full_batch_project
        _LOG.info("H3: saving project for %s", output_path)
        path = _auto_save_full_batch_project(cache, output_path, final_id, settings, clip_count, frame_count)
        _LOG.info("H3: project saved: %s", path)
        return {"project_autosave_path": path}
    except Exception as exc:
        # An archive failure must not discard the successfully exported video
        # or abort an unattended queue. Surface it in both the log and preview.
        _LOG.error("H3 Auto Save Project failed (video preserved): %s", exc)
        return {"project_autosave_error": str(exc)}



# Preview slots can be hardlinks to the same source inode. Their mtime cannot
# encode publish order; track rotation explicitly while ComfyUI is running.
_RELAY_PREVIEW_LAST_USED = {}


def _relay_preview_temp_path(final_id, source, *, copy_only=False):
    """Browser preview independent of the 3 original preview rotation slots."""
    root = _preview_temp_root()
    root.mkdir(parents=True, exist_ok=True)
    safe_id = _safe_name(final_id)
    candidates = [root / f"h3_motion_preview_{safe_id}_relay_{slot}.mp4" for slot in range(3)]
    published = globals().get("_RELAY_PREVIEW_LAST_USED", {})
    newest = sorted(candidates, key=lambda p: published.get(str(p),
                    p.stat().st_mtime_ns if p.exists() else -1))
    # Prefer a currently missing slot, then replace the oldest. On Windows a
    # browser-opened file may be locked: try the next slot instead.
    for path in newest:
        staged = path.with_name(path.stem + f"_{uuid.uuid4().hex}.tmp.mp4")
        try:
            if copy_only:
                shutil.copy2(source, staged)
            else:
                try:
                    os.link(source, staged)
                except OSError:
                    shutil.copy2(source, staged)
            os.replace(staged, path)
            published[str(path)] = time.time_ns()
            return path
        except OSError:
            continue
        finally:
            staged.unlink(missing_ok=True)
    raise RuntimeError("RelayVSR: all three preview slots are locked by the browser.")


def _restore_relay_preview_item(final_id, fps, data_path, manifest=None, expected_detail=None, face_source=False):
    """Restore RelayVSR from persistent project cache, not disposable ComfyUI temp.

    No inference, model load, decode, or modification of the persistent output.
    Legacy RelayVSR sidecars without an H3 source binding are not trusted:
    a new Relay Final Decode upgrades them using the current finished movie.
    """
    cache = Path(data_path).with_suffix(".relayvsr_x2.mp4")
    sidecar = Path(data_path).with_suffix(".relayvsr_x2.json")
    try:
        if not cache.is_file() or cache.stat().st_size <= 0 or not sidecar.is_file():
            return None
        from .relayvsr_final import relay_cache_is_current
        # A stored source SHA by itself is not sufficient: it may refer to an
        # earlier H3 export. Require the exact current H3 cache identity.
        if not relay_cache_is_current(
            data_path, manifest, source_check=False, expected_detail=expected_detail, expected_face_source=face_source
        ):
            _LOG.info("RelayVSR restore skipped: H3 source cache does not match upscale")
            return None
        # Re-publish into a fresh /view-safe temp slot after each restart.
        # The persistent .relayvsr_x2.mp4 and its signature remain untouched.
        preview = _relay_preview_temp_path(final_id, cache)
        return _comfy_media_item(preview, fps, "temp")
    except (OSError, ValueError, TypeError) as exc:
        _LOG.warning("RelayVSR preview restore unavailable: %s", exc)
        return None


def _clear_relay_cache_after_disabled_decode(data_path, final_id):
    """Discard only this project's Relay cache and this Final Decode's temp previews.

    Called after a *successful* H3 Final Decode with RelayVSR explicitly OFF.
    Never remove exported videos, H3 clips, decoded segments, or other projects.
    A Windows browser may have an open preview file; a locked temp slot is
    harmless, so we log and continue without failing the H3 export.
    """
    root = Path(data_path)
    files = [
        root.with_suffix(".relayvsr_x2.mp4"),
        root.with_suffix(".relayvsr_x2.json"),
    ]
    if final_id is not None:
        preview_root = _preview_temp_root()
        safe_id = _safe_name(final_id)
        files.extend(
            preview_root / f"h3_motion_preview_{safe_id}_relay_{slot}.mp4"
            for slot in range(3)
        )

    for path in files:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _LOG.warning("RelayVSR cleanup could not delete %s: %s", path, exc)


def _finish_with_optional_relay(result, *, enabled, data_path, unique_id,
                                fps, workflow, prompt, detail_percent=50,
                                final_path=None, relay_requested=False,
                                audio_bitrate="192k", relay_cache_path=None, face_source=False):
    if not enabled:
        # An unfinished Clip-by-Clip run with Relay ON must NOT purge an
        # existing upscale. Only an explicit OFF + successful Final Decode
        # triggers the project-specific cache cleanup.
        if not relay_requested:
            _clear_relay_cache_after_disabled_decode(data_path, unique_id)
        return result
    from .relayvsr_final import upscale_finished_video, _h3_cache_identity
    infos = result.get("ui", {}).get("h3_preview_info") or []
    info = infos[0] if infos else {}
    source = final_path or info.get("relay_source_path") or info.get("autosave_path")
    if not source:
        raise RuntimeError("RelayVSR x2: Final Decode did not return a finished video path.")
    # RelayVSR starts only AFTER the native Final Decode has finalized its
    # video/audio, all seam fixes, and metadata on disk.
    upscaled, was_cached = upscale_finished_video(
        source, relay_cache_path if relay_cache_path is not None else data_path, _find_ffmpeg(), workflow=workflow, prompt=prompt,
        detail=float(detail_percent) / 100.0,
        h3_state=_h3_cache_identity(data_path),
        fps_override=float(fps), audio_bitrate=audio_bitrate, face_source=face_source,
    )
    preview = _relay_preview_temp_path(unique_id, upscaled)
    result["ui"]["h3_relay_video"] = [_comfy_media_item(preview, fps, "temp")]
    if infos:
        info["relayvsr_x2_ready"] = True
        info["relayvsr_x2_reused"] = bool(was_cached)
        info["relayvsr_x2_output"] = str(upscaled)
        info["final_output_path"] = str(upscaled)
    output_values = tuple(result["result"])
    result["result"] = (_video_output_from_path(upscaled), *output_values[1:])
    return result

def _finish_final_decode_and_autosave(
    result, *, cache, original_path=None, data_path, unique_id, fps, workflow,
    prompt, relay_enabled, relay_requested, relay_detail=50,
    autosave_settings=None, clip_count=0, frame_count=0,
    audio_bitrate="192k", face_options=None,
):
    """One postprocessing order for ALL H3 modes: H3 -> FaceRefine -> Relay -> Auto Save.

    An optional Relay failure must not discard the completed native H3 video or
    suppress its portable project backup. Do not preserve any old Relay preview
    in the returned UI after such a failure.
    """
    infos = result.get("ui", {}).get("h3_preview_info") or []
    info = infos[0] if infos and isinstance(infos[0], dict) else None
    original_path = original_path or (info or {}).get("relay_source_path") or (info or {}).get("autosave_path")
    if original_path is None:
        raise RuntimeError("H3 Final Decode: finished original video path is missing")
    relay_failed = False
    interrupted_exception = None
    face_requested = bool((face_options or {}).get("requested"))
    face_done = False
    face_failed = False
    # Always invalidate a previous baked result when a new native final is
    # published (including partial previews). Keep the generation cache intact.
    from pathlib import Path
    if face_requested or Path(data_path).with_suffix(".face_final.json").exists():
        from .face_refine_final import clear_face_cache
        try:
            clear_face_cache(data_path)
        except OSError as exc:
            _LOG.warning("FaceRefine: previous preview cache cleanup failed: %s", exc)
    if (face_options or {}).get("enabled"):
        delivery = face_options.get("delivery")
        profile = face_options.get("export_profile")
        delivery_kwargs = {}
        try:
            from .face_refine_final import replace_final_with_faces
            model, clip = getattr(cache, "face_refine_runtime", (None, None))
            profile = (face_options or {}).get("export_profile")
            if profile is not None:
                profile = dict(profile)
                if str((info or {}).get("mode", "")).endswith("clip_by_clip"):
                    # Clip-by-Clip's normal saved preview is H.264 CRF17/fast.
                    profile.update(codec="H.264", crf=17, preset="fast")
                else:
                    manifest = _load_manifest_from_paths(data_path, Path(data_path).with_suffix(".json")) or {}
                    profile.update(manifest.get("full_batch_export_profile") or {})
            delivery = face_options.get("delivery")
            delivery_kwargs = {}
            if delivery is not None:
                delivery_kwargs = {"delivery": delivery, "source_profile": face_options.get("export_profile"),
                                   "expected_frames": frame_count,
                                   "sync_mode": "incremental" if str((info or {}).get("mode", "")).endswith("clip_by_clip") else "full"}
            face_video, item = replace_final_with_faces(
                original_path, data_path, unique_id, fps, model, clip,
                face_options.get("vae"), face_options.get("settings"), workflow, prompt,
                export_profile=profile, **delivery_kwargs)
            if delivery is not None:
                delivered = delivery.get("result", {})
                result["result"] = (result["result"][0], delivered.get("video_editor_batch"))
                if info is not None:
                    info.update(delivered)
            result["result"] = (face_video, *tuple(result["result"])[1:])
            # h3_video is the actual final preview. Keep the neutral preview
            # reference for the non-destructive color editor only.
            ui = result.setdefault("ui", {})
            face_done = True
            if delivery is not None and delivery.get("post_commit_interrupt") is not None:
                interrupted_exception = delivery.pop("post_commit_interrupt")
                relay_enabled = False
                relay_failed = True  # Never package a stale upscale.
            if item is not None:
                ui["h3_neutral_video"] = ui.get("h3_video", [])
                ui["h3_video"] = [item]
            if info is not None:
                info.update({"face_refine_ready": item is not None, "final_output_path": str(original_path),
                             "color_preview_baked": item is not None})
                if item is None:
                    info["face_refine_warning"] = "Corrected export saved; corrected preview unavailable."
        except BaseException as exc:
            is_interrupt = any(cls.__name__ == "InterruptProcessingException" for cls in type(exc).__mro__)
            if not isinstance(exc, Exception) and not is_interrupt:
                raise
            face_failed = True
            if is_interrupt:
                interrupted_exception = exc
            _LOG.error("FaceRefine failed/interrupted; preserving H3 original and Auto Save: %s", exc)
            if info is not None:
                info.update({"face_refine_ready": False, "face_refine_error": str(exc)})
            # Native delivery was deferred until FaceRefine finished. Restore
            # it on failure from already decoded caches, never via sampling/VAE.
            if delivery is not None and (delivery.get("save") or delivery.get("editor")) and not delivery.get("committed"):
                try:
                    from .face_refine_delivery import export_original_clips
                    source_profile = face_options.get("export_profile")
                    sync_mode = delivery_kwargs.get("sync_mode", "full")
                    if sync_mode == "full":
                        source_profile = profile
                    delivered = export_original_clips(original_path,data_path,fps,profile,source_profile,
                        delivery,workflow,prompt,sync_mode,audio_bitrate,allow_decode=not is_interrupt)
                    result["result"] = (result["result"][0], delivered.get("video_editor_batch"))
                    if info is not None:
                        info.update(delivered)
                except Exception as export_exc:
                    _LOG.warning("FaceRefine: original clip delivery unavailable: %s",export_exc)
                    if info is not None:
                        info["individual_clips_error"] = str(export_exc)
        finally:
            if delivery is not None and delivery.get("debug_preview"):
                result.setdefault("ui", {})["h3_face_debug_video"] = [delivery["debug_preview"]]
            # Release before RelayVSR and Auto Save, not only after the node exits.
            release = getattr(cache, "release_face_refine_runtime", None)
            if release is not None:
                release(unique_id)
            model = clip = None
    try:
        if face_failed:
            relay_enabled = False
        if not face_failed and interrupted_exception is None:
            result = _finish_with_optional_relay(
                result, enabled=relay_enabled, data_path=data_path, unique_id=unique_id,
                fps=fps, workflow=workflow, prompt=prompt, detail_percent=relay_detail,
                final_path=original_path, relay_requested=relay_requested,
                audio_bitrate=audio_bitrate, face_source=face_done,
            )
    except BaseException as exc:
        is_interrupt = any(cls.__name__ == "InterruptProcessingException"
                           for cls in type(exc).__mro__)
        if not relay_enabled or (not isinstance(exc, Exception) and not is_interrupt):
            raise
        relay_failed = True
        if is_interrupt:
            interrupted_exception = exc
        _LOG.error("RelayVSR failed/interrupted; preserving H3 original and Auto Save: %s", exc)
        result.setdefault("ui", {}).pop("h3_relay_video", None)
        if info is not None:
            info.update({"relayvsr_x2_ready": False, "relayvsr_x2_error": str(exc)})
        # Relay processing cannot replace the H3 VIDEO output before success.
    if info is not None:
        effective_settings = dict(autosave_settings) if autosave_settings else autosave_settings
        if (relay_failed or (face_requested and not face_done)) and effective_settings is not None:
            # Save H3 even on an interrupted upscale; never package an old Relay.
            effective_settings["relayvsr_cache_allowed"] = False
        info.update(_maybe_auto_save_project(
            cache, original_path, unique_id, effective_settings, clip_count, frame_count,
        ))
    if interrupted_exception is not None:
        raise interrupted_exception
    return result



class MiniMaxH3MotionContextDiskFinalDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cache": (CACHE_TYPE,),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                # Compatibility-only input. The frontend hides it and export()
                # ignores its value; keeping its original position prevents old
                # workflow widgets_values arrays from shifting every later field.
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
                "filename_prefix": ("STRING", {"default": "MiniMax_H3_cached"}),
                "output_directory": ("STRING", {"default": ""}),
                "codec": (["H.264", "H.264 CPU (libx264)", "H.265 / HEVC", "FFV1 lossless"], {
                    "default": "H.264",
                    "tooltip": "H.264 automatically uses NVIDIA NVENC hardware encoding when available, with transparent libx264 CPU fallback. Choose H.264 CPU (libx264) to force software encoding.",
                }),
                "crf": ("INT", {"default": 17, "min": 0, "max": 51, "step": 1}),
                "preset": (["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"], {"default": "fast"}),
                "audio_bitrate": (["128k", "192k", "256k", "320k"], {"default": "192k"}),
                "autoplay": ("BOOLEAN", {"default": True, "tooltip": "Auto-play the video preview when generating finishes or the node is loaded."}),
                "auto_save_project": ("BOOLEAN", {"default": False, "tooltip": "Save a portable .ext project beside each completed Full Batch video. All three modes supported. Ignored in Clip-by-Clip and for interrupted batches. Large projects add disk space and saving time."}),
                "save_individual_clips": ("BOOLEAN", {"default": False, "tooltip": "Full Batch (also completed Clip-by-Clip with FaceRefine ON). Export each final user-visible clip beside the assembled video, with final video treatment and audio. Disabled leaves the existing export path unchanged."}),
                # Appended after all existing widgets; old positional values stay valid.
                "relayvsr_x2": ("BOOLEAN", {"default": False, "tooltip": "Optional RelayVSR x2 on the COMPLETE finished video only. Automatically downloads official weights once when missing. Keeps the H3 original."}),
                "relayvsr_detail": ("INT", {"default": 50, "min": 0, "max": 100, "step": 1, "tooltip": "RelayVSR x2 detail strength in percent (0 = bicubic-like, 100 = full generated detail). Default 50%. Affects only the RelayVSR output, never H3 clips."}),
                "face_refine_enabled": ("BOOLEAN", {"default": False, "tooltip": "Restore faces after the complete final video, before RelayVSR."}),
                "face_refine_settings": ("STRING", {"default": '{"max_faces":10,"min_face_height":12,"max_face_height":180,"confidence":0.2,"crop_factor":2.2,"window_seconds":4.0,"detect_cuts":true,"denoise":0.25,"steps":2,"sampler_name":"euler","scheduler":"simple","seed":42,"blend":1.0,"colour_match":1.0,"debug_face_boxes":false}', "multiline": False}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("VIDEO", "VIDEO_EDITOR_BATCH")
    RETURN_NAMES = ("video", "editor_batch")
    FUNCTION = "export"
    CATEGORY = "MiniMax H3"
    OUTPUT_NODE = True

    @capture_final_decode
    def export(
        self,
        cache,
        vae,
        audio_vae,
        fps,
        filename_prefix,
        output_directory,
        codec,
        crf,
        preset,
        audio_bitrate,
        autoplay=True,
        unique_id=None,
        prompt=None,
        extra_pnginfo=None,
        auto_save_project=False,
        save_individual_clips=False,
        relayvsr_x2=False,
        relayvsr_detail=50,
        face_refine_enabled=False,
        face_refine_settings="{}",
    ):
        data_path, manifest_path, manifest = _load_manifest(cache)
        # FPS is cache metadata, never a user choice. The compatibility widget
        # value above is deliberately ignored so old workflows keep their widget
        # positions without being able to alter H3 timing.
        fps = float(manifest.get("fps", FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"Disk Final Decode: invalid cached fps {fps!r}.")
        workflow = _workflow_from_extra_pnginfo(extra_pnginfo)
        editor_connected = _video_editor_output_connected(prompt, unique_id, 1)
        editor_batch_requested = bool(editor_connected and isinstance(cache, dict))
        effective_save_individual_clips = bool(save_individual_clips) or bool(editor_batch_requested)
        project_autosave_settings = None
        if auto_save_project:
            project_autosave_settings = {
                "filename_prefix": filename_prefix, "output_directory": output_directory,
                "codec": codec, "crf": crf, "preset": preset,
                "audio_bitrate": audio_bitrate, "autoplay": autoplay,
                "auto_save_project": True,
                "save_individual_clips": bool(save_individual_clips),
                "relayvsr_x2": bool(relayvsr_x2),
                "relayvsr_detail": int(relayvsr_detail),
                "face_refine_enabled": bool(face_refine_enabled),
                "face_refine_settings": face_refine_settings,
            }
        segments = [dict(x) for x in manifest.get("segments", [])]
        if not segments:
            raise ValueError("Disk Final Decode: empty cache.")
        interrupted = bool(cache.get("interrupted", False)) if isinstance(cache, dict) else False
        project_total_clips = int(cache.get("project_total_clips") or 0) if isinstance(cache, dict) else 0
        snapshot_count = int(cache.get("snapshot_count", len(segments))) if isinstance(cache, dict) else len(segments)
        if interrupted:
            snapshot_count = max(1, min(len(segments), snapshot_count))
            segments = segments[:snapshot_count]
        # Relay works on the FINISHED video only. Clip-by-Clip previews before
        # the last clip and interrupted batches keep their original output.
        final_ready = bool(
            not interrupted and
            (not isinstance(cache, dict) or str(cache.get("run_mode", "full_batch")) != "clip_by_clip"
             or (project_total_clips > 0 and len(segments) >= project_total_clips))
        )
        relay_final_ready = bool(relayvsr_x2 and final_ready)
        face_options = dict(enabled=bool(face_refine_enabled and final_ready),
                            requested=bool(face_refine_enabled), vae=vae,
                            settings=face_refine_settings, export_profile={"codec": codec, "crf": crf, "preset": preset, "audio_bitrate": audio_bitrate},
                            delivery={"save": bool(save_individual_clips), "editor": bool(editor_batch_requested)})
        sequence_mode = str(manifest.get("sequence_mode") or "ref2va").lower()
        if sequence_mode == "ref2va_independent":
            from .ref2va_independent import export_final as export_ref2va_independent_final
            finished = export_ref2va_independent_final(
                cache=cache, vae=vae, audio_vae=audio_vae, fps=fps,
                filename_prefix=filename_prefix, output_directory=output_directory,
                codec=codec, crf=crf, preset=preset, audio_bitrate=audio_bitrate,
                unique_id=unique_id, workflow=workflow, prompt=prompt,
                project_autosave_settings=None,  # centralized after optional RelayVSR
                face_refine_final_ready=face_options["enabled"],
                save_individual_clips=bool(save_individual_clips and not face_options["enabled"]),
                editor_batch_requested=bool(editor_batch_requested and not face_options["enabled"]),
            )
            info = (finished.get("ui", {}).get("h3_preview_info") or [{}])[0]
            return _finish_final_decode_and_autosave(
                finished, cache=cache, data_path=data_path, unique_id=unique_id,
                fps=fps, workflow=workflow, prompt=prompt,
                relay_enabled=relay_final_ready, relay_requested=bool(relayvsr_x2),
                relay_detail=relayvsr_detail, autosave_settings=project_autosave_settings,
                face_options=face_options,
                clip_count=len(segments), frame_count=int(info.get("preview_frames", 0)),
                audio_bitrate=audio_bitrate,
            )
        if sequence_mode == "fl2va":
            from .fl2va_engine import export_fl2va_final
            finished = export_fl2va_final(
                cache=cache, vae=vae, audio_vae=audio_vae, fps=fps,
                filename_prefix=filename_prefix, output_directory=output_directory,
                codec=codec, crf=crf, preset=preset, audio_bitrate=audio_bitrate,
                unique_id=unique_id, workflow=workflow, prompt=prompt,
                project_autosave_settings=None,  # centralized after optional RelayVSR
                face_refine_final_ready=face_options["enabled"],
                save_individual_clips=bool(save_individual_clips and not face_options["enabled"]),
                editor_batch_requested=bool(editor_batch_requested and not face_options["enabled"]),
            )
            info = (finished.get("ui", {}).get("h3_preview_info") or [{}])[0]
            return _finish_final_decode_and_autosave(
                finished, cache=cache, data_path=data_path, unique_id=unique_id,
                fps=fps, workflow=workflow, prompt=prompt,
                relay_enabled=relay_final_ready, relay_requested=bool(relayvsr_x2),
                relay_detail=relayvsr_detail, autosave_settings=project_autosave_settings,
                face_options=face_options,
                clip_count=len(segments), frame_count=int(info.get("preview_frames", 0)),
                audio_bitrate=audio_bitrate,
            )
        source_meta = _source_meta(manifest)
        source_frames = _source_frame_count(source_meta)
        color_timeline = _color_timeline(segments, float(fps), source_frames=source_frames)

        ffmpeg = _find_ffmpeg()

        out_dir = _resolve_final_output_directory(output_directory)

        # clip_by_clip keeps its fast progressive-preview path, but now also
        # persists that complete current sequence after every rendered clip.
        # The already encoded preview is reused directly: no extra sampling and
        # no second VAE decode are performed for the autosave.
        effective_mode = str(cache.get("run_mode", "full_batch")) if isinstance(cache, dict) else "full_batch"
        if effective_mode == "clip_by_clip":
            progress = _FinalDecodeNativeProgress(unique_id, total=6)
            clip_by_clip_export_profile = normalize_full_batch_export_profile({
                "codec": codec, "crf": crf, "preset": preset,
            })
            (
                preview_path,
                preview_frames,
                seam_shift,
                previous_clip,
                preview_cache_mode,
            ) = _export_live_candidate_preview(
                data_path=data_path,
                manifest_path=manifest_path,
                manifest=manifest,
                segments=segments,
                vae=vae,
                audio_vae=audio_vae,
                fps=float(fps),
                ffmpeg=ffmpeg,
                unique_id=unique_id,
                progress=progress,
                export_profile=clip_by_clip_export_profile,
            )
            progress.advance()  # preview encode/cache/concat completed

            # Preserve every persistent export, including candidate rerenders.
            # The rolling browser preview remains separate from timestamped files.
            autosave_path = _replace_output_from_preview(
                preview_path, out_dir, filename_prefix,
                ffmpeg=ffmpeg, color_timeline=color_timeline,
                copy_only=face_options["enabled"],
            )
            _embed_final_metadata_in_place(autosave_path, workflow=workflow, prompt=prompt)
            progress.advance()

            editor_batch = None
            if bool(editor_batch_requested) and not face_options["enabled"]:
                try:
                    live_manifest = _load_manifest_from_paths(data_path, manifest_path) or manifest
                    live_segments = [dict(x) for x in live_manifest.get("segments", [])]
                    live_manifest, live_segments = _ensure_ref2va_audio_cache(
                        data_path, manifest_path, live_manifest, vae, audio_vae, float(fps),
                        count=len(live_segments), progress=None,
                    )
                    editor_segment_paths = []
                    for i in range(len(live_segments)):
                        adjustment = _normalize_color_adjustment(live_segments[i].get("color_adjustment"))
                        live_manifest, final_segment_path, _ = _ensure_ref2va_final_segment_cache(
                            data_path, manifest_path, live_manifest, i, vae, float(fps), ffmpeg,
                            clip_by_clip_export_profile, progress=None, color_adjustment=adjustment,
                        )
                        editor_segment_paths.append(final_segment_path)
                        live_segments = [dict(x) for x in live_manifest.get("segments", [])]
                    editor_batch = _export_video_editor_batch_from_cached_segments(
                        ffmpeg=ffmpeg,
                        segment_paths=editor_segment_paths,
                        data_path=data_path,
                        manifest=live_manifest,
                        segments=live_segments,
                        fps=float(fps),
                        output_path=autosave_path,
                        export_profile=clip_by_clip_export_profile,
                        audio_bitrate=audio_bitrate,
                        token=f"clip_editor_{_safe_name(unique_id)}_{uuid.uuid4().hex[:8]}",
                        workflow=workflow,
                        prompt=prompt,
                        source_meta=source_meta,
                        sync_mode="incremental",
                    )
                    manifest = live_manifest
                    segments = live_segments
                except Exception as exc:
                    _LOG.error("H3 Video Editor Clip-by-Clip bridge failed: %s", exc)
                    editor_batch = {
                        "version": 1,
                        "source": "MiniMaxH3Extender",
                        "source_id": _video_editor_source_id(data_path),
                        "batch_id": _video_editor_batch_id(
                            data_path, [], segments, clip_by_clip_export_profile
                        ),
                        "sync_mode": "incremental",
                        "project_order": _video_editor_project_order(manifest, segments),
                        "fps": float(fps),
                        "clips": [],
                        "error": str(exc),
                    }

            total_frames = int(manifest.get("final_frame_count", 0)) + int(source_frames)
            total_duration = float(total_frames / float(fps))
            size = _cache_size_mb(data_path, manifest_path)
            item = _comfy_media_item(preview_path, fps, "temp")
            progress.finish()
            status_shift = (
                f"full_preview_cached_{len(segments)}_clips_shift_{int(seam_shift)}"
            )

            result = {
                "ui": {
                    "h3_video": [item],
                    "h3_preview_info": [{
                        "mode": "clip_by_clip",
                        "clip": int(len(segments)),
                        "previous_clip": (
                            None if previous_clip is None else int(previous_clip)
                        ),
                        "seam_shift": int(seam_shift),
                        "cache_mode": str(preview_cache_mode),
                        "preview_frames": int(preview_frames),
                        "total_clips": int(len(segments)),
                        "autosave_path": str(autosave_path),
                        "color_timeline": color_timeline,
                        "color_preview_baked": False,
                    }],
                },
                "result": (
                    _video_output_from_path(autosave_path),
                    editor_batch if bool(editor_batch_requested) else None,
                ),
            }
            return _finish_final_decode_and_autosave(
                result, cache=cache, original_path=autosave_path, data_path=data_path,
                unique_id=unique_id, fps=fps, workflow=workflow, prompt=prompt,
                relay_enabled=relay_final_ready, relay_requested=bool(relayvsr_x2),
                relay_detail=relayvsr_detail, autosave_settings=project_autosave_settings,
                face_options=face_options,
                clip_count=len(segments), frame_count=total_frames,
                audio_bitrate=audio_bitrate,
            )

        # Full Batch is strictly incremental and keeps a separate exact-final
        # video sidecar per clip. CRF/preset/codec are frozen when the Extender
        # starts the batch; Final Decode never transcodes an already compressed
        # cache and never has a project-wide VideoVAE path.
        progress = _FinalDecodeNativeProgress(
            unique_id,
            total=max(
                8,
                5 + (2 * len(segments))
                + (len(segments) if bool(effective_save_individual_clips) else 0),
            ),
        )
        requested_profile = normalize_full_batch_export_profile({
            "codec": codec, "crf": crf, "preset": preset,
        })
        manifest, export_profile = _resolve_full_batch_export_profile(
            manifest_path, manifest, requested_profile, context="H3 Final Decode"
        )

        manifest, segments = _ensure_ref2va_audio_cache(
            data_path,
            manifest_path,
            manifest,
            vae,
            audio_vae,
            float(fps),
            count=len(segments),
            progress=progress,
        )
        if interrupted:
            segments = [dict(x) for x in segments[:snapshot_count]]
        color_timeline = _color_timeline(segments, float(fps), source_frames=source_frames)
        token = f"full_exact_{_safe_name(unique_id)}_{uuid.uuid4().hex[:8]}"

        # Ensure only missing/dirty exact-final clips. Fresh v2.5.8 Full Batch
        # runs already created all these files upstream from the first VAE decode,
        # so this loop normally performs zero VideoVAE work.
        exact_segment_paths = []
        for i in range(len(segments)):
            manifest, final_segment_path, _decoded_now = _ensure_ref2va_final_segment_cache(
                data_path,
                manifest_path,
                manifest,
                i,
                vae,
                float(fps),
                ffmpeg,
                export_profile,
                progress=progress,
            )
            exact_segment_paths.append(final_segment_path)
        all_manifest_segments = [dict(x) for x in manifest.get("segments", [])]
        segments = all_manifest_segments[:len(segments)]
        color_timeline = _color_timeline(segments, float(fps), source_frames=source_frames)

        # Browser preview remains neutral H.264 and independent of final quality.
        # Its assembly is also video stream-copy from the preview checkpoints.
        manifest, committed_path, _committed_video_path = _sync_committed_preview(
            data_path,
            manifest_path,
            manifest,
            len(segments),
            vae,
            audio_vae,
            float(fps),
            ffmpeg,
            token,
        )
        progress.advance()
        preview_path = _publish_full_preview(committed_path, unique_id)
        expected_frames = int(_final_frame_count(segments)) + int(source_frames)

        extension = _full_batch_export_profile_extension(export_profile)
        output_path = _next_output_path(out_dir, filename_prefix, extension)
        source_final_segment = (
            _ensure_source_final_video(data_path, manifest, ffmpeg, export_profile, token)
            if source_meta is not None
            else None
        )
        final_video_mode, individual_export_info = _export_final_from_exact_segment_caches(
            ffmpeg=ffmpeg,
            segment_paths=exact_segment_paths,
            data_path=data_path,
            segments=segments,
            fps=float(fps),
            output_path=output_path,
            export_profile=export_profile,
            audio_bitrate=audio_bitrate,
            token=token,
            save_individual_clips=bool(save_individual_clips and not face_options["enabled"]),
            editor_batch_requested=bool(editor_batch_requested and not face_options["enabled"]),
            workflow=workflow,
            prompt=prompt,
            progress=progress,
            source_meta=source_meta,
            source_segment_path=source_final_segment,
            manifest=manifest,
        )

        _embed_final_metadata_in_place(output_path, workflow=workflow, prompt=prompt)
        progress.advance()

        _LOG.info(
            "H3 incremental Full Decode: clips=%d frames=%d interrupted=%s video=%s output=%s",
            len(segments), expected_frames, bool(interrupted), final_video_mode, output_path,
        )
        item = _comfy_media_item(preview_path, fps, "temp")
        progress.finish()
        result = {
            "ui": {
                "h3_video": [item],
                "h3_preview_info": [{
                    **individual_export_info,
                    "mode": "full_batch_incremental",
                    "clip": int(len(segments)),
                    "preview_frames": int(expected_frames),
                    "total_clips": int(project_total_clips if interrupted else len(segments)),
                    "preview_clips": int(len(segments)),
                    "interrupted": bool(interrupted),
                    "cache_mode": "decoded_segments_incremental",
                    "final_video_mode": str(final_video_mode),
                    "color_timeline": color_timeline,
                    "color_preview_baked": False,
                }],
            },
            "result": (
                _video_output_from_path(output_path),
                individual_export_info.get("video_editor_batch") if bool(editor_batch_requested) else None,
            ),
        }
        return _finish_final_decode_and_autosave(
            result, cache=cache, original_path=output_path, data_path=data_path,
            unique_id=unique_id, fps=fps, workflow=workflow, prompt=prompt,
            relay_enabled=relay_final_ready, relay_requested=bool(relayvsr_x2),
            relay_detail=relayvsr_detail, autosave_settings=project_autosave_settings,
            face_options=face_options,
            clip_count=len(segments), frame_count=expected_frames,
            audio_bitrate=audio_bitrate,
        )


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3MotionContextDiskJoin": MiniMaxH3MotionContextDiskJoin,
    "MiniMaxH3MotionContextDiskFinalDecode": MiniMaxH3MotionContextDiskFinalDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3MotionContextDiskJoin": "MiniMax H3 Motion Context Disk Join",
    "MiniMaxH3MotionContextDiskFinalDecode": "MiniMax H3 Extender Final Decode / Preview",
}
