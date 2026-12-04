"""Download the standard face detector on demand; no pip changes at runtime."""
from __future__ import annotations
from pathlib import Path
import os
import tempfile
import urllib.request
import numpy as np

MODEL_NAME = 'face_yolov8m.pt'
MODEL_URL = 'https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt'


def ensure_detector(folder_paths, interrupt=lambda: None):
    for key in ('ultralytics_bbox', 'ultralytics'):
        try:
            p = folder_paths.get_full_path(key, MODEL_NAME)
            if p and Path(p).is_file() and Path(p).stat().st_size > 0:
                return Path(p)
        except (KeyError, ValueError, AttributeError):
            pass
    root = Path(folder_paths.models_dir)
    for sub in ('ultralytics/bbox', 'ultralytics', 'ultralytics/segm'):
        p = root/sub/MODEL_NAME
        if p.is_file() and p.stat().st_size > 0:
            return p
    target = root/'ultralytics'/'bbox'/MODEL_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f'[H3 FaceRefine] Downloading {MODEL_NAME} to {target}')
    fd, tmp = tempfile.mkstemp(prefix=MODEL_NAME+'.', suffix='.part', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as out, urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            expected = response.headers.get('Content-Length')
            count = 0
            while True:
                interrupt()
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                count += len(block)
        if count < (1 << 20) or (expected and count != int(expected)):
            raise RuntimeError('FaceRefine: detector download incomplete.')
        # Ultralytics PyTorch weights are ZIP checkpoints; reject HTML/errors.
        with open(tmp, 'rb') as f:
            if f.read(4) != b'PK\x03\x04':
                raise RuntimeError('FaceRefine: downloaded detector is not a PyTorch ZIP checkpoint.')
        os.replace(tmp, target)
        return target
    finally:
        Path(tmp).unlink(missing_ok=True)


def scan(images, detector, confidence, minimum, maximum, fps, detect_cuts, interrupt, progress=None, device="cpu", batch_size=1):
    import cv2
    count, height, width, _ = images.shape
    boxes, confs, cuts = [], [], []
    cut_detector = timecode = None
    if detect_cuts:
        import scenedetect
        from scenedetect.detectors import AdaptiveDetector
        from packaging.version import Version
        try:
            from scenedetect import FrameTimecode
        except ImportError:
            from scenedetect.common import FrameTimecode
        cut_detector = AdaptiveDetector(adaptive_threshold=3.0)
        timecode = FrameTimecode
        use_timecode = Version(scenedetect.__version__) >= Version('0.7')
    batch_size = max(1, int(batch_size))
    for start in range(0, count, batch_size):
        interrupt()
        batch = []
        for i in range(start, min(start + batch_size, count)):
            interrupt()
            bgr = cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR)
            if cut_detector is not None:
                small = cv2.resize(bgr, (min(width, 480), max(1, round(height*min(width,480)/width))))
                # Preserve sequential cut detection, including across batch boundaries.
                found = cut_detector.process_frame(timecode(i, fps=float(fps)) if use_timecode else i, small)
                cuts.extend(int(v.get_frames()) if hasattr(v, 'get_frames') else int(v) for v in found)
            batch.append(bgr)
        results = detector.predict(batch, conf=float(confidence), verbose=False,
                                   imgsz=1280, device=str(device), half=False, stream=False)
        if len(results) != len(batch):
            raise RuntimeError('FaceRefine: detector returned an unexpected number of frames.')
        for result in results:
            interrupt()
            entries, scores = [], []
            if result.boxes is not None:
                for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
                    x0,y0,x1,y1 = map(float, box)
                    if not np.isfinite(box).all() or x1 <= x0 or y1 <= y0:
                        continue
                    if minimum <= y1-y0 < maximum:
                        entries.append([x0,y0,x1,y1])
                        scores.append(float(score))
            boxes.append(entries)
            confs.append(scores)
            if progress is not None:
                progress.update(1)
        del result, results, batch
    bounds = [0] + sorted(set(v for v in cuts if 0 < v < count)) + [count]
    return boxes, confs, list(zip(bounds[:-1], bounds[1:]))
