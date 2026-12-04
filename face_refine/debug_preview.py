"""Optional diagnostic preview. Never writes to the original RGB cache."""
from pathlib import Path
import subprocess
import logging
import time
import cv2
import numpy as np


def peak_counts(raw_boxes, selected):
    """Independent maxima, with zero-based frame indices of first occurrence."""
    raw_peak = max(range(len(raw_boxes)), key=lambda i: len(raw_boxes[i]), default=None)
    selected_peak = max(range(len(raw_boxes)), key=lambda i: len(selected.get(i, ())), default=None)
    return (len(raw_boxes[raw_peak]) if raw_peak is not None else 0, raw_peak,
            len(selected.get(selected_peak, ())) if selected_peak is not None else 0, selected_peak)


def count_lines(i, total, raw_count, selected_count, peaks):
    raw_max, raw_at, selected_max, selected_at = peaks
    return (f'Frame {i+1}/{total} | YOLO: {raw_count} | Selected: {selected_count}',
            f'Peak/frame: YOLO {raw_max} | Selected {selected_max}',
            f'Peak frames: YOLO {raw_at+1 if raw_at is not None else "-"} | Selected {selected_at+1 if selected_at is not None else "-"}')


def draw_frame(frame, raw_boxes, selected, *, lines=()):
    rgb = np.array(frame, dtype=np.uint8, copy=True, order='C')
    h, w = rgb.shape[:2]
    def coords(box):
        x1,y1,x2,y2 = map(lambda x: int(round(float(x))), box)
        return (max(0,min(w-1,x1)),max(0,min(h-1,y1))), (max(0,min(w-1,x2)),max(0,min(h-1,y2)))
    for box in raw_boxes:
        cv2.rectangle(rgb, *coords(box), (255, 220, 0), 1)
    for number, box in selected:
        a,b = coords(box)
        cv2.rectangle(rgb, a,b,(0,255,90),2)
        bw,bh = int(round(box[2]-box[0])),int(round(box[3]-box[1]))
        label = f'F{number} {bw}x{bh}'
        (tw,th),base = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.42,1)
        x = max(0,min(a[0],w-tw-4)); y = max(th+3,a[1]-3)
        cv2.rectangle(rgb,(x,y-th-3),(min(w-1,x+tw+3),min(h-1,y+base)),(0,0,0),-1)
        cv2.putText(rgb,label,(x+1,y),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,255,90),1,cv2.LINE_AA)
    if lines:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(.55, max(.24, w / 850.0))
        # Fit the whole counter within the source frame, even for narrow clips.
        widest = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in lines)
        if widest > w-10:
            scale *= max(1, w-10) / widest
        sizes = [cv2.getTextSize(line, font, scale, 1)[0] for line in lines]
        step = max(th for _, th in sizes) + 6
        cv2.rectangle(rgb, (0, 0), (min(w-1, max(tw for tw, _ in sizes)+8), min(h-1, step*len(lines)+3)), (0,0,0), -1)
        for j, line in enumerate(lines):
            cv2.putText(rgb, line, (4, (j+1)*step-2), font, scale, (255,255,255), 1, cv2.LINE_AA)
    return rgb


def write_preview(ffmpeg, frames, raw_boxes, selected, fps, target, log, interrupt):
    """Stream annotated RGB to H.264, no full-sized duplicate raw file."""
    target = Path(target)
    peaks = peak_counts(raw_boxes, selected)
    raw_max, raw_at, selected_max, selected_at = peaks
    logging.getLogger(__name__).info(
        'FaceRefine Debug: peak simultaneous boxes per frame: YOLO=%d (frame %s), selected=%d (frame %s)',
        raw_max, raw_at+1 if raw_at is not None else '-', selected_max, selected_at+1 if selected_at is not None else '-')
    _,h,w,_ = frames.shape
    cmd = [ffmpeg,'-nostdin','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast',
           '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
    try:
        with open(log,'wb') as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
            try:
                for i, frame in enumerate(frames):
                    interrupt()
                    current = selected.get(i, ())
                    lines = count_lines(i, len(frames), len(raw_boxes[i]), len(current), peaks)
                    proc.stdin.write(draw_frame(frame,raw_boxes[i],current,lines=lines).tobytes())
                proc.stdin.close()
                while proc.poll() is None:
                    interrupt(); time.sleep(.05)
                if proc.returncode:
                    raise RuntimeError('debug FFmpeg failed: '+Path(log).read_text(errors='replace')[-1000:])
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                if not proc.stdin.closed:
                    proc.stdin.close()
    except BaseException:
        target.unlink(missing_ok=True)
        raise
