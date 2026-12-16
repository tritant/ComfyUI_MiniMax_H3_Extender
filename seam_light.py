"""Local exposure and colour stabilization for H3 Motion Context continuations."""
import logging

import numpy as np
import torch

_LOG = logging.getLogger(__name__)


def _local_offsets(cv, frames):
    """Estimate a smooth RGB correction in 8-bit units. No output pixels are warped.

    Track small changes between adjacent frames. Integrating their low-frequency
    component from both ends of the interval gives the deviation from a steady
    lighting ramp along the motion, without averaging moving edges across time.
    """
    h, w = frames[0].shape[:2]
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray = [cv.cvtColor(f.round().clip(0, 255).astype(np.uint8), cv.COLOR_RGB2GRAY)
            for f in frames]

    def warp(field, coords):
        return cv.remap(field, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    def smooth(field):
        return cv.GaussianBlur(field, (0, 0), max(1.5, min(h, w) / 64))

    changes, maps, scores = [], [], []
    for i in range(1, len(frames)):
        coords = grid + flow.calc(gray[i], gray[i - 1], None)
        diff = frames[i] - warp(frames[i - 1], coords)
        # Exclude disocclusions, unreliable motion and cuts. A large mismatch
        # must never be treated as an exposure error.
        error = np.max(np.abs(diff), axis=2)
        if not np.isfinite(error).all() or np.mean(error > 24) > 0.22:
            return None
        weight = np.clip((24 - error) / 12, 0, 1)
        weight[(coords[..., 0] < 0) | (coords[..., 0] > w - 1) |
               (coords[..., 1] < 0) | (coords[..., 1] > h - 1)] = 0
        change = smooth(diff * weight[..., None]) / np.maximum(smooth(weight), .45)[..., None]
        maps.append(coords)
        changes.append(change)
        scores.append(float(np.abs(change).mean()))

    # Only a disturbance at the join can enable this pass. Use the subsequent
    # steps as the local noise floor so ordinary motion does not trigger it.
    peak = max(scores[:3])
    baseline = float(np.median(scores[4:]))
    if peak < max(1.35, 1.65 * baseline):
        return None

    # changes[i] lives in frame i+1. Transport the sums, never the RGB image.
    left = [changes[0]]
    for i in range(1, len(changes) - 1):
        left.append(warp(left[-1], maps[i]) + changes[i])
    right = np.zeros_like(left[0])
    for i in range(len(changes) - 1, 0, -1):
        forward = grid + flow.calc(gray[i], gray[i + 1], None)
        right = warp(right + changes[i], forward)
        t = i / len(changes)
        delta = t * right - (1 - t) * left[i - 1]
        # Bound local exposure and tint separately. Ease out onto the untouched
        # endpoint and suppress tiny changes due to flow/quantization noise.
        y = cv.cvtColor(delta, cv.COLOR_RGB2GRAY)[..., None]
        correction = y.clip(-12, 12) + (delta - y).clip(-6, 6)
        left[i - 1] = correction * min(1., (1 - t) * 3)
    if np.max([np.abs(x).mean() for x in left[:3]]) < .65:
        return None
    return left, peak, baseline


@torch.no_grad()
def stabilize_seam(previous, current, span=12):
    """Apply only bounded, low-frequency offsets to the start of the new clip."""
    if len(previous) < 1 or len(current) <= span or span < 6:
        return current
    h, w = map(int, current.shape[1:3])
    if min(h, w) < 48:
        return current
    try:
        import cv2 as cv
    except ImportError:
        _LOG.warning("H3 Final Decode: OpenCV unavailable, keeping global seam correction.")
        return current

    # Limit optical flow to small CPU thumbnails. Only one full-resolution
    # frame at a time crosses the device boundary, even for long sequences.
    scale = min(1., 448 / max(w, h))
    size = (round(w * scale), round(h * scale))
    if min(size) < 48:
        return current

    def thumbnail(frame):
        rgb = frame[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy()
        return cv.resize(rgb, size, interpolation=cv.INTER_AREA) * 255

    try:
        frames = [thumbnail(previous[-1])] + [thumbnail(current[k]) for k in range(span + 1)]
        result = _local_offsets(cv, frames)
    except (cv.error, AttributeError) as exc:
        _LOG.warning("H3 Final Decode: local seam analysis unavailable (%s)", exc)
        return current
    if result is None:
        return current
    offsets, peak, baseline = result
    for k, small in enumerate(offsets):
        frame = current[k, ..., :3]
        delta = cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR)
        rgb = torch.from_numpy(delta).to(frame.device)
        rgb.mul_(1 / 255).add_(frame).clamp_(0, 1)
        frame.copy_(rgb)
        del rgb, delta
    _LOG.info("H3 Final Decode: local seam corrected (%d frames, peak=%.2f, baseline=%.2f /255)",
              span, peak, baseline)
    return current
