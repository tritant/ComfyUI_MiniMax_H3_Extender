"""Lazy adaptation of the upstream atlas planner; yields one job at a time."""
from __future__ import annotations
import math
import numpy as np
import torch
from .core import _affine_crop_batch
from .atlas_engine import _track_sharpness
from .scheduler import build_tracks, h3_padded_length, interpolate_track, plan_windows, plan_progressive_windows, score_tracks, minimum_track_detections

# Retain the previously supported H3 spatial range. A 384px crop gives
# small faces a useful reconstruction canvas without unvalidated tiny shapes.
ATLAS_MIN = 384
ATLAS_MAX = 1344
ATLAS_ALIGNMENT = 32
ATLAS_OVERSAMPLE = 1.25


def atlas_canvas(crop_side):
    """One square canvas per track, sized for its largest eligible crop."""
    required = math.ceil(float(crop_side) * ATLAS_OVERSAMPLE / ATLAS_ALIGNMENT) * ATLAS_ALIGNMENT
    return min(ATLAS_MAX, max(ATLAS_MIN, required))


def _maximal_windows(segments, fps, progressive=True):
    """Use the largest possible H3 windows. One face usually means one VAE job.

    If the requested face span fits within the existing 362-frame limit,
    keep it in one window. Split only longer spans.
    """
    windows = []
    index = 0
    for shot_index, bounds in enumerate(segments):
        start, end = int(bounds[0]), int(bounds[1])
        if end <= start:
            continue
        length = end - start
        if length <= 362:
            source = list(range(start, end))
            windows.append({
                "index": index,
                "shot_index": shot_index,
                "start": start,
                "end": end,
                "new_start": start,
                "new_end": end,
                "source": source,
                "context_frames": 0,
                "new_frames": length,
                "valid_frames": length,
                "padded_frames": h3_padded_length(length),
                "weights": [1.0] * length,
            })
            index += 1
            continue
        if progressive:
            chunked = plan_progressive_windows([(start, end)], float(fps), 362.0 / max(float(fps), 1.0), 0.0)
            for item in chunked:
                item = dict(item)
                item["index"] = index
                item["shot_index"] = shot_index
                windows.append(item)
                index += 1
        else:
            chunked = plan_windows([(start, end)], float(fps), 362.0 / max(float(fps), 1.0), 0.0)
            for item in chunked:
                item = dict(item)
                item["index"] = index
                item["shot_index"] = shot_index
                windows.append(item)
                index += 1
    return windows


class AtlasPlanner:
    def iter_jobs(
        self, images, face_pick, fps, detector, confidence, max_faces_to_refine,
        max_window_seconds, window_overlap_seconds,
        crop_factor, min_face_height_px, min_visibility_ratio, skip_already_clear,
        clear_face_height_px, track_max_gap, smooth_window, size_smooth_window,
        _progressive=True, *, debug_selected=None,
    ):
        import comfy.model_management as mm

        frame_count, height, width, _channels = images.shape
        if int(face_pick.get("frames", -1)) != int(frame_count):
            raise ValueError("face_pick and images have different frame counts")
        all_boxes, all_confs = face_pick["boxes"], face_pick["confs"]
        segments = face_pick["segments"]
        if not segments:
            segments = [(0, int(frame_count))]

        tracks = build_tracks(
            all_boxes, all_confs, segments, int(width), int(height),
            max_gap=int(track_max_gap), fps=float(fps),
        )
        sharpness: dict[int, float] = {}
        for track in tracks:
            # Same cheap rejection rules as score_tracks; do not score discarded crops.
            indices = [i for i, found in enumerate(track.detected) if found]
            if len(indices) < minimum_track_detections(fps, len(track.detected)) or len(indices)/max(1,track.end-track.start) < min_visibility_ratio:
                continue
            heights = [float(track.boxes[i][3])-float(track.boxes[i][1]) for i in indices]
            if np.percentile(heights,90) < min_face_height_px or np.mean([track.confidences[i] for i in indices],dtype=np.float64) < 0.12:
                continue
            sharpness.update(_track_sharpness(images, track))
        score_tracks(
            tracks, int(width), int(height), max_faces=int(max_faces_to_refine),
            min_face_height_px=float(min_face_height_px),
            min_visibility_ratio=float(min_visibility_ratio),
            clear_face_height_px=float(clear_face_height_px),
            skip_clear_faces=bool(skip_already_clear), fps=float(fps), sharpness=sharpness,
        )
        selected = [track for track in tracks if track.selected]
        selected.sort(key=lambda track: track.selection_rank)
        if not selected:
            reasons = "; ".join(track.reason for track in tracks[:6])
            print(f"[H3 FaceRefine] No eligible face tracks. {reasons}")
            return

        state_by_id: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for track in selected:
            state_by_id[track.track_id] = interpolate_track(
                track, int(smooth_window), int(size_smooth_window)
            )
        # Geometry must be fixed across every window of a track's latent chain.
        # Size from the actual smoothed source crop, not max_face_height nor
        # the number of people. Ignore detections that cannot be pasted.
        canvas_by_id = {}
        summary_by_id = {}
        span_by_id = {}
        for track in selected:
            states, detected, _ = state_by_id[track.track_id]
            eligible_indices = [i for i, found in enumerate(detected)
                                if found and track.boxes[i] is not None
                                and min_face_height_px <= float(track.boxes[i][3] - track.boxes[i][1]) < clear_face_height_px]
            if not eligible_indices:
                continue
            eligible_boxes = [track.boxes[i] for i in eligible_indices]
            eligible_heights = [max(float(states[i, 3]), float(track.boxes[i][3] - track.boxes[i][1]))
                                for i in eligible_indices]
            # Keep the real timeline between first and last eligible detection.
            # Internal gaps remain in place; only empty leading/trailing frames
            # are removed. Source indices stay relative to the original shot.
            span_by_id[track.track_id] = (eligible_indices[0], eligible_indices[-1] + 1)
            side = min(max(8.0, max(eligible_heights) * float(crop_factor)), float(width), float(height))
            canvas = atlas_canvas(side)
            canvas_by_id[track.track_id] = canvas
            max_w = max(float(box[2] - box[0]) for box in eligible_boxes)
            max_h = max(float(box[3] - box[1]) for box in eligible_boxes)
            summary_by_id[track.track_id] = {
                "face_w": int(round(max_w)),
                "face_h": int(round(max_h)),
                "atlas": int(canvas),
            }
        selected = [track for track in selected if track.track_id in canvas_by_id]
        face_number_by_id = {track.track_id: (idx + 1) for idx, track in enumerate(selected)}
        if selected:
            print(f"[H3 FaceRefine] {len(selected)} face tracks selected for restoration.")
            for face_index, track in enumerate(selected, start=1):
                summary = summary_by_id[track.track_id]
                start, end = span_by_id[track.track_id]
                print(f"[H3 FaceRefine] Face {face_index}: {summary['face_w']}x{summary['face_h']} px -> Atlas {summary['atlas']}x{summary['atlas']}, {end-start} source frames")
                if debug_selected is not None:
                    _, detected, _ = state_by_id[track.track_id]
                    for i, found in enumerate(detected):
                        box = track.boxes[i]
                        if found and box is not None and min_face_height_px <= float(box[3] - box[1]) < clear_face_height_px:
                            debug_selected(i, face_index, box)
        # Plan independently for each face, not the entire shot. Keep the
        # previous round-by-round face order within each shot where possible.
        planned = []
        for group_index, track in enumerate(selected):
            start, end = span_by_id[track.track_id]
            windows = _maximal_windows([(start, end)], float(fps), progressive=_progressive)
            keep = max(5, max(int(w.get("context_frames", 0)) for w in windows))
            for window_index, window in enumerate(windows):
                window["shot_index"] = track.shot_index
                planned.append((track.shot_index, window_index, group_index, track,
                                window, len(windows), keep))
        planned.sort(key=lambda item: item[:3])
        job_index = 0
        for _, window_index, group_index, track, window, total_windows, keep in planned:
            mm.throw_exception_if_processing_interrupted()
            source = (list(window["source"]) if _progressive else
                      list(range(int(window["start"]), int(window["end"]))))
            if not any(track.detected[index] and track.boxes[index] is not None
                       and min_face_height_px <= float(track.boxes[index][3] - track.boxes[index][1]) < clear_face_height_px
                       for index in source[int(window.get("context_frames", 0)):]):
                continue
            valid_count = len(source)
            padded_count = h3_padded_length(valid_count)
            padded_source = source + [source[-1]] * (padded_count - valid_count)
            canvas = canvas_by_id[track.track_id]
            cell = canvas
            atlas = torch.zeros(
                (padded_count, canvas, canvas, 3), dtype=images.dtype,
                device=images.device,
            )
            records = []
            states, detected, track_weights = state_by_id[track.track_id]
            crop_boxes, face_rects, record_detected, record_weights = [], [], [], []
            for local_index, source_index in enumerate(padded_source):
                mm.throw_exception_if_processing_interrupted()
                cx, cy, face_w, face_h = states[source_index]
                side = max(8.0, float(face_h) * float(crop_factor))
                side = min(side, float(width), float(height))
                x = min(max(float(cx) - side * 0.5, 0.0), max(0.0, width - side))
                y = min(max(float(cy) - side * 0.5, 0.0), max(0.0, height - side))
                crop_box = (x, y, side, side)
                crop_boxes.append(crop_box)
                face_rects.append((
                    (float(cx) - float(face_w) * 0.5 - x) / side * cell,
                    (float(cy) - float(face_h) * 0.5 - y) / side * cell,
                    float(face_w) / side * cell,
                    float(face_h) / side * cell,
                ))
                is_valid = local_index < valid_count
                record_detected.append(bool(detected[source_index]) if is_valid else False)
                temporal = float(window["weights"][local_index]) if is_valid else 0.0
                actual = track.boxes[source_index]
                actual_h = float(actual[3] - actual[1]) if actual is not None else 0.0
                size_fade = float(np.clip((clear_face_height_px - actual_h) / max(1.0, clear_face_height_px * 0.2), 0.0, 1.0))
                eligible = is_valid and bool(detected[source_index]) and min_face_height_px <= actual_h < clear_face_height_px
                record_weights.append(float(track_weights[source_index]) * temporal * size_fade if eligible else 0.0)
            records.append({
                "track_id": int(track.track_id),
                "score": float(track.score),
                "boxes": crop_boxes,
                "face_rect": face_rects,
                "detected": record_detected,
                "weights": record_weights,
                "origin": (0, 0),
            })
            # One conversion of each source frame per atlas, bounded batches.
            # The exact same float affine transform and CPU bilinear sampling.
            for start in range(0, valid_count, 4):
                mm.throw_exception_if_processing_interrupted()
                end = min(start+4,valid_count)
                batch = images[padded_source[start:end]]
                for record in records:
                    ox,oy = record['origin']
                    tile = _affine_crop_batch(batch,record['boxes'][start:end],cell,cell)
                    atlas[start:end,oy:oy+cell,ox:ox+cell] = tile[..., :3]
                del batch,tile
            if padded_count > valid_count:
                atlas[valid_count:] = atlas[valid_count-1:valid_count]

            representative = []
            for local_index in range(padded_count):
                height_px = min(record["boxes"][local_index][3] / float(crop_factor)
                                for record in records)
                representative.append((0.0, 0.0, height_px * float(crop_factor),
                                       height_px * float(crop_factor)))
            face_number = int(face_number_by_id.get(track.track_id, group_index + 1))
            current_window_number = int(window_index + 1)
            transform = {
                "accelerated_version": 2 if _progressive else 1,
                "job_index": int(job_index),
                "window_index": int(window_index),
                "window_number": current_window_number,
                "window_total": total_windows,
                "group_index": int(group_index),
                "face_index": face_number,
                "track_id": int(track.track_id),
                "boxes": representative,
                "canvas": (canvas, canvas),
                "src_size": (int(width), int(height)),
                "frames": int(padded_count),
                "valid_frames": int(valid_count),
                "source": padded_source,
                "source_frames": int(frame_count),
                "segments": [(0, int(padded_count))],
                "absent": [False] * padded_count,
                "detected": [True] * padded_count,
                "weights": [1.0] * padded_count,
                "crop_factor": float(crop_factor),
                "multi_face_tracks": records,
                "atlas_cell": int(cell),
                "atlas_layout": "1x1",
            }
            if _progressive:
                transform.update({
                    "progressive_handoff": True,
                    "shot_index": int(window["shot_index"]),
                    "chain_id": f"shot-{int(window['shot_index'])}-track-{int(track.track_id)}",
                    "handoff_context_frames": int(window["context_frames"]),
                    "handoff_keep_frames": keep,
                    "new_frames": int(window["new_frames"]),
                    "new_start": int(window["new_start"]),
                    "new_end": int(window["new_end"]),
                })
            yield atlas, transform
            del atlas
            job_index += 1
