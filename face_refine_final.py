"""Final Decode adapter for the private adaptive FaceRefine engine."""
import json
from pathlib import Path
import math
import logging
import os
import shutil
import tempfile
import uuid

_LOG = logging.getLogger(__name__)

DEFAULTS = {"max_faces": 10, "min_face_height": 12,
            "max_face_height": 180, "confidence": 0.20, "crop_factor": 2.2,
            "window_seconds": 4.0, "detect_cuts": True, "denoise": 0.25,
            "steps": 2, "sampler_name": "euler", "scheduler": "simple",
            "seed": 42, "blend": 1.0, "colour_match": 1.0, "debug_face_boxes": False}
DEFAULT_JSON = json.dumps(DEFAULTS, separators=(",", ":"))


def parse_settings(raw):
    incoming = json.loads(raw or "{}") if isinstance(raw, str) else raw
    if not isinstance(incoming, dict):
        raise ValueError("FaceRefine: settings must be an object")
    result = dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        if key not in incoming:
            continue
        value = incoming[key]
        if type(default) is bool:
            if type(value) is not bool:
                raise ValueError(f"FaceRefine: invalid {key}")
        elif type(default) is int:
            if type(value) is not int:
                raise ValueError(f"FaceRefine: invalid {key}")
        elif type(default) is float:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"FaceRefine: invalid {key}")
            value = float(value)
        elif not isinstance(value, str):
            raise ValueError(f"FaceRefine: invalid {key}")
        result[key] = value
    limits = {"max_faces": (1,32), "min_face_height": (4,256),
              "max_face_height": (8,1024), "confidence": (.05,.95), "crop_factor": (1.2,3.0),
              "window_seconds": (1,15), "denoise": (.05,1), "steps": (1,100),
              "seed": (0,2**64-1), "blend": (0,1), "colour_match": (0,1)}
    for key,(low,high) in limits.items():
        if not low <= result[key] <= high:
            raise ValueError(f"FaceRefine: {key} outside supported range")
    if result["min_face_height"] >= result["max_face_height"]:
        raise ValueError("FaceRefine: invalid face-height range")
    return result


def face_cache_paths(data_path):
    root = Path(data_path)
    return root.with_suffix(".face_final.mp4"), root.with_suffix(".face_final.json")


def _preview_cache_file(data_path, meta):
    video, _ = face_cache_paths(data_path)
    name = meta.get("preview_file")
    if name is None:
        return video
    # Only accept a locally generated sibling, never an arbitrary path.
    import re
    if not isinstance(name, str) or not re.fullmatch(
            re.escape(video.stem) + r"\.[0-9a-f]{32}\.mp4", name):
        raise ValueError("Invalid FaceRefine cache filename")
    return video.with_name(name)


def clear_face_cache(data_path):
    # Never touch the neutral per-clip/committed preview or timestamped exports.
    video, sidecar = face_cache_paths(data_path)
    sidecar.unlink(missing_ok=True)
    for path in [video, *video.parent.glob(video.stem + ".*.mp4")]:
        if path != video:
            try:
                _preview_cache_file(data_path, {"preview_file": path.name})
            except ValueError:
                continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            _LOG.warning("FaceRefine: old baked preview is locked: %s", path)


def _cleanup_stale_staging(parent):
    """Remove only staging directories explicitly owned by a dead process.

    Never remove an active render, an unknown directory or a user export.
    """
    try:
        import psutil
    except ImportError:
        return
    for path in Path(parent).glob(".h3_face_*"):
        try:
            if not path.is_dir() or path.is_symlink():
                continue
            marker = json.loads((path / ".facerefine-owner.json").read_text(encoding="utf-8"))
            if marker.get("format") != 1:
                continue
            pid = int(marker["pid"])
            if pid <= 0 or pid == os.getpid():
                continue
            try:
                proc = psutil.Process(pid)
                if abs(proc.create_time() - float(marker["created"])) < 1:
                    continue
            except psutil.NoSuchProcess:
                pass
            shutil.rmtree(path)
            _LOG.info("FaceRefine: removed abandoned staging directory %s", path)
        except (OSError, ValueError, TypeError, KeyError, psutil.Error):
            continue


def _mark_staging(path):
    try:
        import psutil
    except ImportError:
        return
    try:
        (Path(path) / ".facerefine-owner.json").write_text(json.dumps({
            "format": 1, "pid": os.getpid(), "created": psutil.Process().create_time()
        }), encoding="utf-8")
    except (OSError, psutil.Error):
        pass


def publish_face_preview(final_id, source, fps):
    """Copy-only preview, so a browser cannot lock the cache or export inode."""
    from . import motion_context_disk as d
    try:
        path = d._relay_preview_temp_path(str(final_id) + "_face", source, copy_only=True)
    except (OSError, RuntimeError) as exc:
        # All bounded slots can be locked in Windows. Use a unique temp copy;
        # ComfyUI cleans its temp directory on restart.
        _LOG.warning("FaceRefine: preview rotation unavailable, using isolated copy: %s", exc)
        path = d._preview_temp_root() / ("h3_motion_preview_face_fallback_" + uuid.uuid4().hex + "_relay_0.mp4")
        try:
            shutil.copy2(source, path)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    return d._comfy_media_item(path, fps, "temp")


def current_face_cache(data_path, manifest=None, *, portable=False):
    """Return the baked presentation cache only if bound to the current H3 chain."""
    from .relayvsr_final import _h3_cache_identity
    video, sidecar = face_cache_paths(data_path)
    try:
        if not sidecar.is_file():
            return None
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        # Portable archives always use the canonical filename.
        if not portable:
            video = _preview_cache_file(data_path, meta)
        if not video.is_file() or not video.stat().st_size:
            return None
        identity = _h3_cache_identity(data_path, manifest)
        state = meta.get("h3_state", {})
        if meta.get("format") != 1 or not isinstance(state, dict):
            return None
        if (state.get("manifest_sha256") != identity["manifest_sha256"] if portable else state != identity):
            return None
        if not isinstance(meta.get("source_sha256"), str) or len(meta["source_sha256"]) != 64:
            return None
        if meta.get("preview_bytes") != video.stat().st_size:
            return None
        return video, meta
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def relay_matches_face(data_path, face):
    """Do not restore/package an upscale of the uncorrected H3 movie."""
    try:
        meta = json.loads(Path(data_path).with_suffix(".relayvsr_x2.json").read_text(encoding="utf-8"))
        return bool(face and meta.get("source_sha256") == face[1]["source_sha256"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _dependency_message():
    import sys
    requirements = Path(__file__).resolve().with_name("requirements.txt")
    return ("FaceRefine: missing dependency. Install the Extender requirements via ComfyUI Manager "
            f'or run: "{sys.executable}" -m pip install -r "{requirements}"; restart ComfyUI.')


def refine_finished_video(source, model, clip, vae, settings, *, destination=None, export_profile=None, raw_input=None, encode_callback=None, debug_path=None):
    if model is None or clip is None:
        raise ValueError("FaceRefine: live MODEL/CLIP missing from cache. Run the connected MiniMax H3 Extender with its normal model and CLIP inputs.")
    try:
        from .face_refine.node import MiniMaxH3FaceRefine
    except ImportError as exc:
        raise RuntimeError(_dependency_message()) from exc
    from .motion_context_disk import _video_output_from_path
    source = Path(source).resolve()
    if destination is None:
        raise ValueError("FaceRefine: staged output destination required")
    destination = Path(destination)
    try:
        parsed = parse_settings(settings)
        debug_enabled = parsed.pop("debug_face_boxes")
        debug_kwargs = {"debug_path": debug_path} if debug_enabled and debug_path is not None else {}
        MiniMaxH3FaceRefine().run(model=model, clip=clip, vae=vae,
            video=_video_output_from_path(source), filename_prefix="H3_FaceRefine",
            sigmas=None, output_override=destination, export_profile=export_profile,
            raw_input=raw_input, encode_callback=encode_callback, **parsed, **debug_kwargs)
    except ImportError as exc:
        raise RuntimeError(_dependency_message()) from exc
    except RuntimeError as exc:
        if isinstance(exc.__cause__, ImportError):
            raise RuntimeError(_dependency_message()) from exc
        raise
    if not destination.is_file() or not destination.stat().st_size:
        raise RuntimeError("FaceRefine did not produce a finished video")
    return destination


def replace_final_with_faces(source, data_path, final_id, fps, model, clip, vae, settings,
                             workflow, prompt, export_profile=None, *, delivery=None, source_profile=None,
                             expected_frames=None, sync_mode="full"):
    """Commit the corrected export first; preview/cache failures are non-fatal."""
    from . import motion_context_disk as d
    from .relayvsr_final import _h3_cache_identity, _source_digest
    from .face_refine.video_io import run_ffmpeg
    from comfy.model_management import throw_exception_if_processing_interrupted
    source = Path(source)
    data_path = Path(data_path)
    video, sidecar = face_cache_paths(data_path)
    scratch = d._preview_temp_root()
    _cleanup_stale_staging(source.parent)
    _cleanup_stale_staging(scratch)
    # Only the atomic publication candidate belongs on the export volume.
    with tempfile.TemporaryDirectory(prefix=".h3_face_", dir=source.parent, ignore_cleanup_errors=True) as output_tmp, \
         tempfile.TemporaryDirectory(prefix=".h3_face_", dir=scratch, ignore_cleanup_errors=True) as tmp:
        _mark_staging(output_tmp)
        _mark_staging(tmp)
        staged = Path(output_tmp) / ("corrected" + source.suffix)
        used_rgb = []
        delivery_engine = None
        engine_kwargs = {}
        split_warning = None
        if delivery is not None:
            from .face_refine_delivery import (timeline, assemble_rgb, Delivery, verified_exact_paths,
                                                decode_source_rgb, require_scratch_space)
            from .face_refine.video_io import geometry
            manifest = d._load_manifest_from_paths(data_path, data_path.with_suffix(".json")) or {}
            width,height,actual_fps = geometry(d._video_output_from_path(source), source)
            profile = d.normalize_full_batch_export_profile(export_profile)
            source_profile = d.normalize_full_batch_export_profile(
                (manifest.get("full_batch_export_profile") or export_profile) if sync_mode == "full" else source_profile)
            need_clips = bool(delivery.get("save") or delivery.get("editor"))
            segments, prefix, lengths = [], 0, []
            try:
                segments, prefix, lengths = timeline(data_path, manifest, fps)
                if expected_frames and sum(lengths) + prefix != int(expected_frames):
                    raise ValueError("final timeline frame count mismatch")
            except (ValueError, KeyError, TypeError) as exc:
                split_warning = str(exc)
            raw = None
            original_paths = None
            settings_parsed = parse_settings(settings)
            if not split_warning:
                if need_clips and sync_mode == "full" and source_profile == profile:
                    try:
                        original_paths = verified_exact_paths(data_path,manifest,source_profile,segments,lengths)
                    except OSError:
                        pass
                if settings_parsed["blend"] > 0:
                    raw,used_rgb = assemble_rgb(source,data_path,manifest,source_profile,segments,prefix,lengths,
                                                tmp,width,height,actual_fps,throw_exception_if_processing_interrupted)
            if settings_parsed["blend"] > 0 and raw is None:
                _LOG.info("FaceRefine: using existing final video (no VideoVAE decode)")
                # Decode once and inspect the actual frame count BEFORE any H3 work.
                if expected_frames:
                    require_scratch_space(tmp,int(expected_frames)*width*height*3*2)
                raw, actual_count = decode_source_rgb(source,tmp,width,height,throw_exception_if_processing_interrupted)
                require_scratch_space(tmp,raw.stat().st_size)
                if actual_count != sum(lengths)+prefix:
                    split_warning = split_warning or f"decoded {actual_count} frames; timeline expects {sum(lengths)+prefix}"
            if split_warning:
                _LOG.warning("FaceRefine: %s; correcting whole video without unsafe clip splitting",split_warning)
            delivery_engine = Delivery(tmp,prefix,lengths,profile,need_clips=need_clips and not split_warning,
                                       original_paths=original_paths)
            if settings_parsed["blend"] == 0:
                # No detector, VAE or encoding required for a zero-opacity pass.
                delivery_engine.unchanged = True
            else:
                engine_kwargs = {"raw_input":raw,"encode_callback":delivery_engine.encode}
        if not (delivery_engine is not None and delivery_engine.unchanged):
            debug_path = Path(tmp) / "face_debug.mp4"
            debug_enabled = parse_settings(settings)["debug_face_boxes"] and delivery is not None
            if debug_enabled:
                engine_kwargs["debug_path"] = debug_path
            try:
                refine_finished_video(source, model, clip, vae, settings,
                                      destination=staged, export_profile=export_profile, **engine_kwargs)
            finally:
                if debug_enabled and debug_path.is_file() and debug_path.stat().st_size:
                    try:
                        delivery["debug_preview"] = publish_face_preview(str(final_id) + "_debug", debug_path, fps)
                    except Exception as exc:
                        _LOG.warning("FaceRefine: debug preview unavailable: %s", exc)
        if not (delivery_engine is not None and delivery_engine.unchanged):
            d._embed_final_metadata_in_place(staged, workflow=workflow, prompt=prompt)
        throw_exception_if_processing_interrupted()
        # Validate the VIDEO wrapper before replacing the native export.
        result_video = d._video_output_from_path(source)
        if not (delivery_engine is not None and delivery_engine.unchanged):
            os.replace(staged, source)
        if delivery is not None:
            delivery["committed"] = True
        for rgb in used_rgb:
            try: rgb.unlink(missing_ok=True)
            except OSError: pass
        if delivery_engine is not None and (delivery.get("save") or delivery.get("editor")):
            try:
                if split_warning and not delivery_engine.unchanged:
                    raise ValueError("FaceRefine: corrected video saved; clip boundaries unavailable: " + split_warning)
                if delivery_engine.unchanged:
                    from .face_refine_delivery import export_original_clips
                    delivery["result"] = export_original_clips(source,data_path,fps,profile,source_profile,delivery,workflow,prompt,sync_mode,(export_profile or {}).get("audio_bitrate","192k"))
                else:
                    delivery["result"] = delivery_engine.export_clips(
                        data_path, manifest, segments, source, fps,
                        (export_profile or {}).get("audio_bitrate", "192k"), workflow,prompt,
                        delivery.get("save"),delivery.get("editor"),sync_mode)
            except BaseException as exc:
                if not isinstance(exc, Exception) and not any(c.__name__ == "InterruptProcessingException" for c in type(exc).__mro__):
                    raise
                _LOG.warning("FaceRefine: corrected final saved; corrected clip export failed: %s",exc)
                delivery["result"] = {"individual_clips_error": str(exc)}
                if any(c.__name__ == "InterruptProcessingException" for c in type(exc).__mro__):
                    delivery["post_commit_interrupt"] = exc
        # Nothing below may roll back the completed output. Invalidate the old
        # binding before publishing a new one, and never link a browser preview.
        try:
            clear_face_cache(data_path)
        except OSError as exc:
            _LOG.warning("FaceRefine: cache invalidation unavailable: %s", exc)
        item = None
        try:
            with tempfile.TemporaryDirectory(prefix="h3_face_cache_", dir=data_path.parent,
                                             ignore_cleanup_errors=True) as cache_tmp:
                staged_preview = Path(cache_tmp) / "preview.mp4"
                if source.suffix.lower() == ".mp4":
                    shutil.copy2(source, staged_preview)
                else:
                    if delivery is not None and delivery.get("post_commit_interrupt") is not None:
                        raise delivery["post_commit_interrupt"]
                    ffmpeg = d._find_ffmpeg()
                    run_ffmpeg([ffmpeg, "-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a?",
                                "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(staged_preview)],
                               Path(cache_tmp) / "preview.log", throw_exception_if_processing_interrupted)
                meta = {"format": 1, "h3_state": _h3_cache_identity(data_path),
                        "source_sha256": _source_digest(source), "preview_bytes": staged_preview.stat().st_size}
                # A legacy hardlinked preview may still lock the canonical cache.
                # Publish a uniquely named internal cache instead, without changing
                # the portable .ext format or the user-facing export name.
                cache_video = video
                try:
                    os.replace(staged_preview, cache_video)
                except OSError:
                    cache_video = video.with_name(video.stem + "." + uuid.uuid4().hex + ".mp4")
                    os.replace(staged_preview, cache_video)
                    meta["preview_file"] = cache_video.name
                try:
                    d._write_json_atomic(sidecar, meta)
                except OSError as exc:
                    _LOG.warning("FaceRefine: corrected export saved; project cache binding failed: %s", exc)
                try:
                    item = publish_face_preview(final_id, cache_video, fps)
                except Exception as exc:
                    _LOG.warning("FaceRefine: corrected export/cache saved; browser preview failed: %s", exc)
        except BaseException as exc:
            if not isinstance(exc, Exception) and not any(c.__name__ == "InterruptProcessingException" for c in type(exc).__mro__):
                raise
            _LOG.warning("FaceRefine: corrected export saved; preview/cache unavailable: %s", exc)
            if delivery is not None and any(c.__name__ == "InterruptProcessingException" for c in type(exc).__mro__):
                delivery["post_commit_interrupt"] = exc
        if item is None and source.suffix.lower() == ".mp4":
            try:
                item = d._comfy_media_item(source, fps, "output")
            except Exception as exc:
                _LOG.warning("FaceRefine: output preview unavailable: %s", exc)
        return result_video, item
