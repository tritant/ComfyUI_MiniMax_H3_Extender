"""Private upstream helpers, MIT; see LICENSE and THIRD_PARTY_NOTICES.md."""
from __future__ import annotations
import os
import numpy as np
import torch
import comfy.nested_tensor
import folder_paths

def _to_bgr_u8(img: torch.Tensor) -> np.ndarray:
    """ComfyUI IMAGE frame [H,W,C] float 0..1 -> BGR uint8 for ultralytics."""
    a = (img[..., :3].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return a[..., ::-1].copy()


def _smooth(vals: np.ndarray, window: int, method: str = "gaussian") -> np.ndarray:
    """Smooth a trajectory with reflected edges. window<=1 is a no-op.

    gaussian       - weighted kernel (sigma = window/6). Much better high-frequency
                     rejection than a boxcar, which has sinc sidelobes and leaves
                     residual jitter. Default.
    savgol         - local polynomial fit. Kills jitter while preserving ramps and
                     curves, so a push-in keeps its shape instead of being flattened.
    moving_average - plain boxcar. Kept for comparison.
    """
    if window <= 1 or len(vals) < 3:
        return vals
    window = min(int(window), len(vals))
    if window % 2 == 0:
        window += 1
    if window < 3:
        return vals
    pad = window // 2
    padded = np.pad(vals, pad, mode="reflect")

    if method == "savgol":
        try:
            from scipy.signal import savgol_filter

            polyorder = 2 if window > 3 else 1
            return np.asarray(savgol_filter(padded, window, polyorder))[pad : pad + len(vals)]
        except Exception:
            method = "gaussian"

    if method == "gaussian":
        x = np.arange(window, dtype=np.float64) - pad
        sigma = max(window / 6.0, 0.5)
        kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
        kernel /= kernel.sum()
    else:
        kernel = np.ones(window, dtype=np.float64) / window

    return np.convolve(padded, kernel, mode="valid")[: len(vals)]


def _affine_crop(img: torch.Tensor, box: tuple, cw: int, ch: int) -> torch.Tensor:
    """Sub-pixel crop+resize in one bilinear sample. img [1,H,W,C] -> [1,ch,cw,C].

    Integer slicing quantises the box to whole pixels, and that rounding is by far the
    largest remaining source of frame-to-frame jitter once the trajectory is smoothed
    (measured jerk 0.58 vs 0.06 for the smoothed float trajectory). Sampling at float
    coordinates removes it entirely.
    """
    import torch.nn.functional as F

    x, y, bw, bh = box
    _, H, W, _ = img.shape
    src = img[..., :3].movedim(-1, 1).float()
    theta = torch.tensor(
        [[[bw / W, 0.0, (2.0 * x + bw) / W - 1.0],
          [0.0, bh / H, (2.0 * y + bh) / H - 1.0]]],
        dtype=torch.float32, device=src.device,
    )
    grid = F.affine_grid(theta, (1, 3, int(ch), int(cw)), align_corners=False)
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.movedim(1, -1).to(img.dtype)


def _affine_crop_batch(img, boxes, cw, ch):
    import torch.nn.functional as F
    _, H, W, _ = img.shape
    src = img[..., :3].movedim(-1,1).float()
    theta = torch.tensor([[[bw/W,0.,(2*x+bw)/W-1.], [0.,bh/H,(2*y+bh)/H-1.]]
                          for x,y,bw,bh in boxes],dtype=torch.float32,device=src.device)
    grid = F.affine_grid(theta,(len(boxes),3,int(ch),int(cw)),align_corners=False)
    return F.grid_sample(src,grid,mode='bilinear',padding_mode='border',align_corners=False).movedim(1,-1).to(img.dtype)


def _gaussian_blur_mask(mask: torch.Tensor, feather: int) -> torch.Tensor:
    """Separable Gaussian blur on a [1,1,H,W] mask. Mirrors Impact Pack's
    tensor_gaussian_blur_mask / feather_mask (sigma = thickness/3)."""
    import torch.nn.functional as F

    if feather <= 0:
        return mask
    k = 2 * int(feather) + 1
    shortest = min(mask.shape[-2], mask.shape[-1])
    if shortest <= k:
        k = max(3, int(shortest / 2) | 1)
    sigma = max(k / 6.0, 0.5)
    x = torch.arange(k, device=mask.device, dtype=torch.float32) - k // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(mask.dtype)
    pad = k // 2
    m = F.conv2d(F.pad(mask, (pad, pad, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="replicate"), g.view(1, 1, k, 1))
    return m


def _face_region_mask(ch: int, cw: int, face_rect, dilation: int, feather: int,
                      shape: str, device, dtype) -> torch.Tensor:
    """FaceDetailer-style paste mask: solid over the FACE box inside the larger crop,
    dilated, then Gaussian-blurred. Everything outside keeps its original pixels.

    Impact Pack core.py:1256 builds exactly this - a crop-sized zeros canvas with 1s only
    where the detected face bbox sits - then blurs it. The generous crop exists to give the
    sampler CONTEXT; it is not what gets composited.
    """
    m = torch.zeros((1, 1, int(ch), int(cw)), device=device, dtype=torch.float32)
    fx, fy, fwd, fhd = face_rect
    fx -= dilation; fy -= dilation
    fwd += 2 * dilation; fhd += 2 * dilation

    if shape == "ellipse":
        yy = torch.arange(ch, device=device, dtype=torch.float32).view(-1, 1)
        xx = torch.arange(cw, device=device, dtype=torch.float32).view(1, -1)
        ccx, ccy = fx + fwd / 2.0, fy + fhd / 2.0
        rx, ry = max(fwd / 2.0, 1.0), max(fhd / 2.0, 1.0)
        m[0, 0] = (((xx - ccx) / rx) ** 2 + ((yy - ccy) / ry) ** 2 <= 1.0).float()
    else:
        x0 = max(0, int(round(fx))); y0 = max(0, int(round(fy)))
        x1 = min(int(cw), int(round(fx + fwd))); y1 = min(int(ch), int(round(fy + fhd)))
        if x1 > x0 and y1 > y0:
            m[0, 0, y0:y1, x0:x1] = 1.0

    return _gaussian_blur_mask(m, feather).clamp(0, 1).to(dtype)


def _feather_mask(h: int, w: int, feather: int, device, dtype) -> torch.Tensor:
    """[h,w] mask: 1 in the core, cosine ramp to 0 over `feather` px at every edge."""
    m = torch.ones((h, w), device=device, dtype=dtype)
    f = int(max(0, min(feather, min(h, w) // 2 - 1)))
    if f <= 0:
        return m
    ramp = 0.5 - 0.5 * torch.cos(
        torch.linspace(0, np.pi, f + 2, device=device, dtype=dtype)[1:-1]
    )
    m[:f, :] *= ramp.view(-1, 1)
    m[h - f :, :] *= ramp.flip(0).view(-1, 1)
    m[:, :f] *= ramp.view(1, -1)
    m[:, w - f :] *= ramp.flip(0).view(1, -1)
    return m


class H3FaceStitch:
    """Paste refined crops back using the per-frame transform, with feather + colour match.

    Mirrors Impact Pack's detailer paste - only the face region composites, through a
    dilated then Gaussian-blurred mask - but warps rather than slices: one batched
    `grid_sample` maps each crop back onto the float box it came from, so a trajectory
    smoothed to sub-pixel precision is not re-quantised on the way home.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_images": ("IMAGE",),
                "refined_crops": ("IMAGE",),
                "transform": ("H3FACEXFORM",),
                "paste_region": (["face_only", "face_ellipse", "full_crop"],
                    {"default": "face_only",
                     "tooltip": "WHAT gets composited back. face_only / face_ellipse paste just "
                                "the detected face box (FaceDetailer's behaviour - the wider "
                                "crop exists to give the sampler context, not to be pasted). "
                                "full_crop pastes the whole crop including hair, shoulders and "
                                "background, which risks a visible rectangle if H3 alters them."}),
                "mask_dilation": ("INT", {"default": 16, "min": 0, "max": 256, "step": 2,
                    "tooltip": "Grow the face box before blurring, in canvas px. Impact Pack "
                               "dilates the same way so the blur has room and the blend does "
                               "not eat into the face itself."}),
                "feather": ("INT", {"default": 6, "min": 0, "max": 256, "step": 2,
                    "tooltip": "Gaussian blur radius on the paste mask, in SOURCE pixels. "
                               "Measured against the final frame, not the canvas, so the blend "
                               "is the same physical width whatever this frame's magnification "
                               "happens to be.\n\n"
                               "Canvas-relative feather is a trap: a 75px crop blown up to 512 "
                               "makes a 40px canvas feather only ~6 source px, while a 720px "
                               "crop makes it ~56. The blend ends up TIGHTEST exactly where the "
                               "face is smallest and the composite needs the most help - which "
                               "reads as a hard edge appearing as a shot zooms out."}),
                "colour_match": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Match the refined crop's per-channel mean/std to the region it "
                               "replaces. The crop and the full frame went through independent "
                               "passes, so without this the face can come back subtly brighter "
                               "or differently tinted and read as pasted on."}),
                "blend": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Global opacity of the refined face. Below 1.0 mixes back toward "
                               "the original - useful to dial back over-sharpening."}),
                "undetected_frames": (["fade_out", "skip", "composite_anyway"],
                    {"default": "fade_out",
                     "tooltip": "What to do on frames where no FACE was found (turned away / "
                                "occluded). ALL frames are still sent through H3 either way - "
                                "that is what keeps it temporally consistent - this only "
                                "controls whether the result is pasted back.\n"
                                "fade_out: ramp the composite to zero across the gap (smooth, "
                                "no pop, recommended).\n"
                                "skip: hard cut - those frames keep original pixels exactly.\n"
                                "composite_anyway: paste regardless. Risks H3 hallucinating a "
                                "face onto the back of a head."}),
            },
            "optional": {
                # OPTIONAL, not required - adding a required input breaks every existing
                # workflow and API caller with "Required input is missing".
                "feather_scales_with_crop": ("BOOLEAN", {"default": False,
                    "tooltip": "Old behaviour: treat feather as CANVAS pixels, so the blend "
                               "narrows as the crop shrinks. Leave off."}),
                "masks": ("MASK", {
                    "tooltip": "Optional per-frame paste masks in CANVAS space, e.g. from "
                               "H3 Face Mask (SAM). Overrides paste_region. This is the "
                               "FaceDetailer bbox+SAM path: the mask follows the actual face so "
                               "the blend falls on the jaw and hairline instead of an arbitrary "
                               "rectangle. With a SAM mask use a SMALL feather (4-8); a "
                               "rectangle needs much more."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Composite H3-refined face crops back into the source frames."

    def run(self, base_images, refined_crops, transform, paste_region, mask_dilation, feather,
            colour_match, blend, undetected_frames="fade_out", masks=None,
            feather_scales_with_crop=False):
        boxes = transform["boxes"]
        if undetected_frames == "composite_anyway":
            weights = None
        elif undetected_frames == "skip":
            weights = [1.0 if d else 0.0 for d in transform.get("detected", [])] or None
        else:
            weights = transform.get("weights")
        B = min(len(boxes), refined_crops.shape[0])
        # Where each crop belongs in the source clip. The track node drops frames the
        # subject is not in, so crops are not necessarily one-per-source-frame.
        source = transform.get("source")
        if not source or len(source) < B:
            source = list(range(min(B, base_images.shape[0])))
            B = len(source)
        if len(source) != base_images.shape[0]:
            print(f"[H3FaceRefine] compositing {B} refined frame(s) into "
                  f"{base_images.shape[0]} source frame(s)")
        elif base_images.shape[0] != refined_crops.shape[0]:
            print(f"[H3FaceRefine] frame count mismatch: base={base_images.shape[0]} "
                  f"refined={refined_crops.shape[0]} transform={len(boxes)} -> using {B}")

        import torch.nn.functional as F

        cw, ch = transform["canvas"]
        W, H = transform["src_size"]
        face_rects = transform.get("face_rect")

        # ---- GPU, batched. The previous version was a per-frame Python loop on CPU
        # tensors: measured at ~1 core of 24 busy with the GPU idle, ~8 minutes for 362
        # frames. Every operation here (affine warp, blur, blend) is a tensor op, so it
        # belongs on the GPU and can be batched over frames.
        import comfy.model_management as mm

        try:
            dev = mm.get_torch_device()
        except Exception:
            dev = base_images.device
        dt = base_images.dtype
        out = base_images[..., :3].clone()

        # chunked so the warped batch does not blow VRAM: N x H x W x 3 at once
        per_frame_mb = (H * W * 3 * 4) / 2 ** 20
        chunk = max(1, min(32, int(1024 / max(per_frame_mb, 1e-6))))

        for c0 in range(0, B, chunk):
            mm.throw_exception_if_processing_interrupted()
            c1 = min(c0 + chunk, B)
            n = c1 - c0

            # feather is given in SOURCE pixels; the mask is built in canvas space, so
            # convert using this chunk's magnification (canvas / crop height). Without
            # this the blend is ~10x tighter on distant frames than on close ones.
            if feather_scales_with_crop:
                f_can = int(feather)
            else:
                bh_mid = float(boxes[(c0 + c1 - 1) // 2][3])
                f_can = int(round(feather * (ch / max(bh_mid, 1.0))))
                f_can = max(1, min(f_can, ch // 3))

            # --- batched paste-mask in canvas space ---
            if masks is not None:
                mk = masks[c0:c1].to(dev).float()
                if mk.shape[-2:] != (ch, cw):
                    mk = F.interpolate(mk.unsqueeze(1), size=(ch, cw),
                                       mode="bilinear", align_corners=False)
                else:
                    mk = mk.unsqueeze(1)
                if mask_dilation > 0:
                    k = 2 * int(mask_dilation) + 1
                    mk = F.max_pool2d(mk, k, stride=1, padding=k // 2)
                mask_can = _gaussian_blur_mask(mk, f_can).clamp(0, 1)
            elif paste_region == "full_crop":
                one = _feather_mask(ch, cw, f_can, dev, torch.float32)
                mask_can = one.view(1, 1, ch, cw).expand(n, 1, ch, cw)
            else:
                mask_can = torch.cat([
                    _face_region_mask(
                        ch, cw,
                        face_rects[i] if face_rects and i < len(face_rects)
                        else (cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5),
                        int(mask_dilation), f_can,
                        "ellipse" if paste_region == "face_ellipse" else "rect",
                        dev, torch.float32)
                    for i in range(c0, c1)], dim=0)

            # --- one affine grid for the whole chunk ---
            th = torch.empty((n, 2, 3), dtype=torch.float32, device=dev)
            for j, i in enumerate(range(c0, c1)):
                x, y, bw, bh = (float(v) for v in boxes[i])
                th[j, 0, 0] = W / bw; th[j, 0, 1] = 0.0
                th[j, 0, 2] = (W - 2.0 * x) / bw - 1.0
                th[j, 1, 0] = 0.0;    th[j, 1, 1] = H / bh
                th[j, 1, 2] = (H - 2.0 * y) / bh - 1.0
            grid = F.affine_grid(th, (n, 3, int(H), int(W)), align_corners=False)

            patch_can = refined_crops[c0:c1, ..., :3].to(dev).movedim(-1, 1).float()
            patch = F.grid_sample(patch_can, grid, mode="bilinear",
                                  padding_mode="zeros", align_corners=False)
            m = F.grid_sample(mask_can.to(dev), grid, mode="bilinear",
                              padding_mode="zeros", align_corners=False).clamp(0, 1)

            patch = patch.movedim(1, -1)                 # [n,H,W,3]
            m = m.movedim(1, -1)                         # [n,H,W,1]
            dst = torch.as_tensor(source[c0:c1], dtype=torch.long, device=out.device)
            base = out[dst].to(dev).float()

            # --- weighted colour match, no boolean gather/scatter ---
            if colour_match > 0.0:
                wsum = m.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                bmu = (base * m).sum(dim=(1, 2), keepdim=True) / wsum
                pmu = (patch * m).sum(dim=(1, 2), keepdim=True) / wsum
                bsd = (((base - bmu) ** 2 * m).sum(dim=(1, 2), keepdim=True)
                       / wsum).sqrt().clamp_min(1e-6)
                psd = (((patch - pmu) ** 2 * m).sum(dim=(1, 2), keepdim=True)
                       / wsum).sqrt().clamp_min(1e-6)
                adj = (patch - pmu) * (bsd / psd) + bmu
                patch = patch + (adj - patch) * float(colour_match)
                patch = patch.clamp(0, 1)

            # --- per-frame opacity (blend x detection weight) ---
            wv = torch.full((n, 1, 1, 1), float(blend), device=dev, dtype=torch.float32)
            if weights is not None:
                for j, i in enumerate(range(c0, c1)):
                    if i < len(weights):
                        wv[j] *= float(weights[i])
            mm_ = m * wv

            out[dst] = ((1.0 - mm_) * base + mm_ * patch).to(out.device, dt)

        return (out,)


class H3InjectVideoLatent:
    """Replace the VIDEO stream of an H3 AV latent with real encoded frames (img2img seed).

    H3's own nodes always build a zeros latent - references are conditioning that is
    re-injected each step, never a starting point - so there is no stock video-to-video
    path. This encodes real frames into the video stream while leaving the audio stream
    intact, which turns SamplerCustomAdvanced + truncated sigmas into ordinary img2img.

    Pair with MiniMaxH3NativeAudioLock for the audio stream, and set strength with
    BasicScheduler's `denoise` - NOT with SplitSigmas. H3's flow-matching shift (12 by
    default) puts even the last split point of a short schedule at an effective sigma
    around 0.8, which rewrites the frame. `denoise` instead builds a longer full-range
    schedule and keeps only its lowest sigmas, so steps and strength stay independent.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "av_latent": ("LATENT",),
                "images": ("IMAGE",),
                "vae": ("VAE",),
            },
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("av_latent", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Encode real frames into the video stream of an H3 joint AV latent."

    def run(self, av_latent, images, vae):
        samples = av_latent.get("samples")
        if samples is None:
            raise KeyError('LATENT is missing "samples".')
        is_nested = isinstance(samples, comfy.nested_tensor.NestedTensor) or getattr(
            samples, "is_nested", False
        )
        if not is_nested:
            raise ValueError(
                "Expected a MiniMax H3 joint AV latent (NestedTensor). Feed the LATENT output "
                "of MiniMaxH3ReferenceToVideo / EmptyMiniMaxH3LatentAV."
            )

        members = list(samples.unbind())
        video_tmpl = members[0]

        encoded = vae.encode(images[..., :3])
        if encoded.ndim == 4:  # [B,C,H,W] -> [1,C,T,H,W]
            encoded = encoded.unsqueeze(0).movedim(1, 2)

        tgt_t, tgt_h, tgt_w = video_tmpl.shape[-3], video_tmpl.shape[-2], video_tmpl.shape[-1]
        got_t, got_h, got_w = encoded.shape[-3], encoded.shape[-2], encoded.shape[-1]
        if (got_h, got_w) != (tgt_h, tgt_w):
            raise ValueError(
                f"Spatial latent mismatch: encoded {got_h}x{got_w} but the AV latent expects "
                f"{tgt_h}x{tgt_w}. The crop canvas and the H3 node's width/height must match "
                f"(both are pixels/16)."
            )
        note = ""
        if got_t != tgt_t:
            # H3 packs 17 pixel frames -> 5 latent frames; a frame count off the 17k+5
            # grid lands here. Trim or pad rather than fail, but say so loudly.
            if got_t > tgt_t:
                encoded = encoded[..., :tgt_t, :, :]
            else:
                pad = video_tmpl[..., : tgt_t - got_t, :, :].to(encoded.device, encoded.dtype)
                encoded = torch.cat([encoded, pad], dim=-3)
            note = (f"  WARNING temporal mismatch: encoded t={got_t} vs latent t={tgt_t} "
                    f"-> {'trimmed' if got_t > tgt_t else 'padded'}. Frame count is probably "
                    f"off H3's 17k+5 grid.\n")

        members[0] = encoded.to(video_tmpl.device, video_tmpl.dtype)
        out = dict(av_latent)
        out["samples"] = comfy.nested_tensor.NestedTensor(tuple(members))

        report = (
            f"injected video latent {tuple(encoded.shape)} into AV latent "
            f"(streams={len(members)})\n{note}"
            f"frames_in={images.shape[0]}  {images.shape[2]}x{images.shape[1]}px"
        )
        return (out, report)


def _renoised_inpaint(model, *, clone=True):
    """Blend held frames toward an original re-noised to the CURRENT sigma.

    H3 hands a preserved region back as 0.999*clean + 0.001*noise, and tells the model
    through per-token timesteps that it sits at H3's conditioning timestep. With that
    telling suppressed the injected latent is far cleaner than the step it lands in, and
    the sampler mixes (1 - mask) of it in on EVERY step, so the disagreement grows with
    the ramp.

    Re-noising puts those frames at the sigma the sampler is actually on, so there is
    nothing left to declare - the latent is simply true. This is what models without a
    conditioning-timestep scheme already do for a masked region. The audio half keeps
    H3's own rescale untouched.
    """
    m = model.clone() if clone else model
    base = getattr(m, "model", None)
    if base is None or not hasattr(base, "scale_latent_inpaint"):
        return m, "this model reads no denoise mask; nothing to re-noise"
    orig = base.scale_latent_inpaint

    def _fn(sigma, noise, latent_image, x=None, denoise_mask=None, **kwargs):
        import comfy.utils
        import comfy.ldm.minimax.model as _mmx
        shapes = getattr(base, "latent_shapes", None)
        if shapes is None or len(shapes) < 2:
            return orig(sigma=sigma, noise=noise, latent_image=latent_image, **kwargs)
        cleans = comfy.utils.unpack_latents(latent_image, shapes)
        noises = comfy.utils.unpack_latents(noise, shapes)
        ms = base.model_sampling
        s = sigma.reshape([sigma.shape[0]] + [1] * (cleans[0].ndim - 1))
        cleans[0] = ms.noise_scaling(s, noises[0], cleans[0])
        scale = base.audio_scale()
        if scale != 1.0:
            sigma_v = sigma.clamp(min=1e-6)
            sigma_a = _mmx.time_shift_sigma(sigma_v, ms.shift, ms.audio_shift)
            factor = (sigma_v / sigma_a) / scale
            cleans[1] = cleans[1] * factor.view(
                factor.shape[:1] + (1,) * (cleans[1].ndim - 1)).to(cleans[1].dtype)
        return comfy.utils.pack_latents(cleans)[0]

    m.add_object_patch("scale_latent_inpaint", _fn)
    return m, "held frames re-noised to the sigma the sampler is on"


def _mask_via_sampler_only(model):
    """Return a clone that keeps this node's per-frame video mask out of the model.

    A mask otherwise reaches the result twice: the sampler blends by it, and H3 also
    shifts each token's timestep by it. The model then predicts at a timestep the latent
    it was handed does not sit at, and that disagreement prints as a repeating grid at
    latent-cell size, for a uniform mask as much as a varying one.

    Only the VIDEO entry is withheld. The audio entry is how the model is told the audio
    is being held, which is what MiniMaxH3NativeAudioLock relies on to drive lipsync;
    this node writes nothing to the audio side and must not disturb what reads it.

    Pair with _renoised_inpaint: withholding the timestep leaves the held frames cleaner
    than the step they sit on, and that re-noises them to match.
    """
    m = model.clone()
    base = getattr(m, "model", None)
    if base is None or not hasattr(base, "_denoise_mask_conds"):
        return m, "this model reads no denoise mask; nothing to keep out of it"

    orig_conds = base._denoise_mask_conds

    def _audio_only_conds(denoise_mask, latent_shapes):
        out = dict(orig_conds(denoise_mask, latent_shapes))
        out.pop("denoise_mask", None)          # video: withheld
        return out                             # audio: passed through untouched

    m.add_object_patch("_denoise_mask_conds", _audio_only_conds)
    return m, "video mask applied by the sampler only; the audio lock reaches the model intact"

