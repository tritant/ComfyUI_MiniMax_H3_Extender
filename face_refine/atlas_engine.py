"""Private atlas conditioning and progressive sampler adapted from FaceRefine Accelerated."""
from __future__ import annotations
import numpy as np
import torch
import comfy.nested_tensor
from .core import _affine_crop, _smooth, _mask_via_sampler_only, _renoised_inpaint
from .scheduler import FaceTrack

def _scalar(value):
    """Unwrap the single-value lists received by an INPUT_IS_LIST node."""

    if isinstance(value, list):
        return value[0] if value else None
    return value


def _track_sharpness(images: torch.Tensor, track: FaceTrack) -> dict[int, float]:
    indices = [index for index, found in enumerate(track.detected) if found]
    if not indices:
        return {track.track_id: 0.0}
    if len(indices) > 12:
        indices = [indices[int(round(x))] for x in np.linspace(0, len(indices) - 1, 12)]
    values = []
    for index in indices:
        box = track.boxes[index]
        state = np.asarray(box, dtype=np.float64)
        x0, y0, x1, y1 = state
        side = max(8.0, max(x1 - x0, y1 - y0) * 1.25)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        height, width = images.shape[1:3]
        x = min(max(cx - side * 0.5, 0.0), max(0.0, width - side))
        y = min(max(cy - side * 0.5, 0.0), max(0.0, height - side))
        crop = _affine_crop(images[index : index + 1], (x, y, side, side), 96, 96)[0, ..., :3]
        gray = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
        lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        values.append(float(lap.float().var().item()))
    raw = float(np.median(values)) if values else 0.0
    normalized = float(np.clip(np.log1p(raw * 2500.0) / 5.0, 0.0, 1.0))
    return {track.track_id: normalized}


def _grid_for_faces(face_count: int):
    side = 1 if face_count <= 1 else 2 if face_count <= 4 else 3
    return side, side


class H3AcceleratedMultiFaceDenoise:
    """Build one spatial-temporal denoise mask for every mapped atlas job."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "av_latent": ("LATENT",),
                "transform": ("H3FACEXFORM",),
                "denoise_multiplier_small_face": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "denoise_multiplier_large_face": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "face_px_small": ("FLOAT", {"default": 30.0, "min": 4.0, "max": 400.0, "step": 1.0}),
                "face_px_large": ("FLOAT", {"default": 120.0, "min": 8.0, "max": 800.0, "step": 1.0}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.1}),
                "smooth_frames": ("INT", {"default": 9, "min": 1, "max": 61, "step": 2}),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING", "MODEL")
    RETURN_NAMES = ("av_latent", "report", "model")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = "Apply independent denoise strengths to every face cell in one H3 pass."

    def run(
        self, model, av_latent, transform, denoise_multiplier_small_face,
        denoise_multiplier_large_face, face_px_small, face_px_large, gamma,
        smooth_frames,
    ):
        patched, note = self.prepare_model(model)
        output, report = self.build_mask(
            av_latent, transform, denoise_multiplier_small_face,
            denoise_multiplier_large_face, face_px_small, face_px_large,
            gamma, smooth_frames)
        return output, report + "\n" + note, patched

    @staticmethod
    def prepare_model(model):
        # One direct child of the workflow's MODEL. Do not create a temporary
        # parent patcher: ComfyUI tracks loaded patchers and their parents by
        # weak reference, and a dead intermediate parent can orphan an entry.
        patched, note = _mask_via_sampler_only(model)
        patched, renote = _renoised_inpaint(patched, clone=False)
        return patched, note + "\n" + renote

    @staticmethod
    def build_mask(av_latent, transform, denoise_multiplier_small_face,
                   denoise_multiplier_large_face, face_px_small, face_px_large,
                   gamma, smooth_frames):
        # Only the mask depends on an atlas. No model clone or patch here.
        samples = av_latent.get("samples")
        if samples is None or not (
            isinstance(samples, comfy.nested_tensor.NestedTensor)
            or getattr(samples, "is_nested", False)
        ):
            raise ValueError("Expected a MiniMax H3 joint AV latent (NestedTensor).")
        members = list(samples.unbind())
        video = members[0]
        latent_t, latent_h, latent_w = (int(value) for value in video.shape[-3:])
        records = transform.get("multi_face_tracks") or []
        if not records:
            raise ValueError("Transform contains no accelerated face records")
        lo, hi = float(face_px_small), float(face_px_large)
        if hi <= lo:
            raise ValueError("face_px_large must be greater than face_px_small")
        crop_factor = max(float(transform.get("crop_factor", 2.5)), 1e-6)

        import torch.nn.functional as functional

        curves, descriptions = [], []
        for index, record in enumerate(records):
            face_heights = np.asarray(
                [float(box[3]) / crop_factor for box in record["boxes"]], dtype=np.float64
            )
            position = np.clip((face_heights - lo) / (hi - lo), 0.0, 1.0) ** float(gamma)
            strength = float(denoise_multiplier_small_face) + (
                float(denoise_multiplier_large_face) - float(denoise_multiplier_small_face)
            ) * position
            # The source detector weights suppress H3 changes when a face is occluded.
            visibility = np.asarray(record.get("detected") or [True] * len(strength), dtype=np.float64)
            strength = _smooth(strength, int(smooth_frames), "gaussian")
            visibility = _smooth(visibility, int(smooth_frames), "gaussian")
            strength = np.clip(strength * visibility, 0.0, 1.0)
            curves.append(strength)
            descriptions.append(
                f"track {record.get('track_id', index)}: face {face_heights.min():.1f}-"
                f"{face_heights.max():.1f}px, multiplier {strength.min():.2f}-{strength.max():.2f}"
            )
        temporal = torch.from_numpy(np.stack(curves)).float().unsqueeze(1)
        temporal = functional.interpolate(
            temporal, size=latent_t, mode="linear", align_corners=True
        ).squeeze(1)
        mask = torch.zeros(
            (1, 1, latent_t, latent_h, latent_w), device=video.device, dtype=torch.float32
        )
        canvas_w, canvas_h = transform["canvas"]
        cell = int(transform["atlas_cell"])
        for index, record in enumerate(records):
            origin_x, origin_y = record["origin"]
            x0 = int(round(float(origin_x) / canvas_w * latent_w))
            x1 = int(round(float(origin_x + cell) / canvas_w * latent_w))
            y0 = int(round(float(origin_y) / canvas_h * latent_h))
            y1 = int(round(float(origin_y + cell) / canvas_h * latent_h))
            mask[0, 0, :, y0:y1, x0:x1] = temporal[index].to(mask.device).view(-1, 1, 1)
        mask = mask.expand(video.shape[0], video.shape[1], -1, -1, -1).contiguous()
        previous = av_latent.get("noise_mask")
        if previous is not None and (
            isinstance(previous, comfy.nested_tensor.NestedTensor)
            or getattr(previous, "is_nested", False)
        ):
            old = list(previous.unbind())
            old[0] = mask.to(old[0].dtype)
            noise_mask = comfy.nested_tensor.NestedTensor(tuple(old))
        else:
            audio_zero = torch.zeros_like(members[1]) if len(members) > 1 else None
            noise_mask = comfy.nested_tensor.NestedTensor(
                (mask.to(video.dtype),) + ((audio_zero,) if audio_zero is not None else ())
            )
        output = dict(av_latent)
        output["noise_mask"] = noise_mask
        report = "accelerated atlas denoise\n  " + "\n  ".join(descriptions)
        return output, report


def _h3_video_latent_frames(pixel_frames: int) -> int:
    """MiniMax H3 VAE temporal shape for a legal 17k+5 pixel timeline."""

    pixel_frames = max(5, int(pixel_frames))
    return 2 if pixel_frames <= 5 else ((pixel_frames - 5) // 17) * 5 + 2


class H3ProgressiveLatentSampler:
    """Sample atlas jobs in order and carry a protected refined latent prefix."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guiders": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_images": ("LATENT",),
                "transforms": ("H3FACEXFORM",),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("sampled_latents", "handoff_report")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = (
        "Sequential sampler for progressive jobs. It copies the preceding refined video "
        "latent tail into the next job and sets its denoise mask to zero at every step."
    )

    def run(self, noise, guiders, sampler, sigmas, latent_images, transforms, previous_by_chain=None, keep_tail=2):
        import comfy.model_management as mm
        import comfy.sample
        import comfy.utils

        noises = noise
        samplers = sampler
        if len(latent_images) != len(transforms):
            raise ValueError(
                f"Progressive input mismatch: {len(latent_images)} latents and "
                f"{len(transforms)} transforms"
            )
        if len(guiders) not in (1, len(latent_images)):
            raise ValueError(
                f"Progressive input mismatch: {len(guiders)} guiders for "
                f"{len(latent_images)} jobs"
            )
        if len(sigmas) not in (1, len(latent_images)):
            raise ValueError(
                f"Progressive input mismatch: {len(sigmas)} sigma schedules for "
                f"{len(latent_images)} jobs"
            )

        order = sorted(range(len(transforms)), key=lambda i: int(transforms[i]["job_index"]))
        if previous_by_chain is None:
            previous_by_chain = {}
        results_by_index: dict[int, dict[str, Any]] = {}
        report_lines = []

        for sequence_index, input_index in enumerate(order):
            mm.throw_exception_if_processing_interrupted()
            transform = transforms[input_index]
            latent = dict(latent_images[input_index])
            samples = latent.get("samples")
            if samples is None or not (
                isinstance(samples, comfy.nested_tensor.NestedTensor)
                or getattr(samples, "is_nested", False)
            ):
                raise ValueError("Expected MiniMax H3 joint AV latents for progressive sampling")

            members = list(samples.unbind())
            chain_id = str(transform.get("chain_id", "default"))
            context_frames = int(transform.get("handoff_context_frames", 0))
            carried_latent_frames = 0
            previous = previous_by_chain.get(chain_id)
            if context_frames:
                if previous is None:
                    raise ValueError(
                        f"Job {transform.get('job_index')} requests a handoff but chain "
                        f"{chain_id!r} has no preceding sampled latent"
                    )
                carried_latent_frames = _h3_video_latent_frames(context_frames)
                carried_latent_frames = min(
                    carried_latent_frames, int(previous.shape[-3]), int(members[0].shape[-3])
                )
                video = members[0].clone()
                video[..., :carried_latent_frames, :, :] = previous[
                    ..., -carried_latent_frames:, :, :
                ].to(video.device, video.dtype)
                members[0] = video
                latent["samples"] = comfy.nested_tensor.NestedTensor(tuple(members))

                mask = latent.get("noise_mask")
                if mask is None or not (
                    isinstance(mask, comfy.nested_tensor.NestedTensor)
                    or getattr(mask, "is_nested", False)
                ):
                    raise ValueError(
                        "Progressive handoff needs H3AcceleratedMultiFaceDenoise before the sampler"
                    )
                mask_members = list(mask.unbind())
                video_mask = mask_members[0].clone()
                video_mask[..., :carried_latent_frames, :, :] = 0.0
                mask_members[0] = video_mask
                latent["noise_mask"] = comfy.nested_tensor.NestedTensor(tuple(mask_members))

            guider = guiders[input_index] if len(guiders) > 1 else guiders[0]
            sigma_values = sigmas[input_index] if len(sigmas) > 1 else sigmas[0]
            noise_object = noises[input_index] if len(noises) > 1 else noises[0]
            sampler_object = samplers[input_index] if len(samplers) > 1 else samplers[0]

            latent_samples = comfy.sample.fix_empty_latent_channels(
                guider.model_patcher,
                latent["samples"],
                latent.get("downscale_ratio_spacial", None),
                latent.get("downscale_ratio_temporal", None),
            )
            latent["samples"] = latent_samples
            progress = comfy.utils.ProgressBar(max(1, len(sigma_values) - 1))
            def on_step(step, x0, x, total_steps):
                progress.update_absolute(step + 1, total_steps)

            sampled = guider.sample(
                noise_object.generate_noise(latent),
                latent_samples,
                sampler_object,
                sigma_values,
                denoise_mask=latent.get("noise_mask"),
                callback=on_step,
                disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
                seed=noise_object.seed,
            ).to(mm.intermediate_device())

            result = dict(latent)
            result.pop("downscale_ratio_spacial", None)
            result.pop("downscale_ratio_temporal", None)
            result["samples"] = sampled
            sampled_video = list(sampled.unbind())[0]
            previous_by_chain[chain_id] = sampled_video[..., -keep_tail:, :, :].detach().cpu().clone()
            results_by_index[input_index] = result
            report_lines.append(
                f"job {transform.get('job_index', sequence_index)} chain={chain_id} "
                f"context={context_frames} pixel/{carried_latent_frames} latent frames "
                f"new={int(transform.get('new_frames', transform.get('valid_frames', 0)))}"
            )

        results = [results_by_index[index] for index in range(len(latent_images))]
        report = (
            f"progressive latent handoff sampled {len(results)} job(s)\n  "
            + "\n  ".join(report_lines)
        )
        print("[H3ProgressiveLatentSampler] " + report.replace("\n", "\n[H3ProgressiveLatentSampler] "))
        return results, report

