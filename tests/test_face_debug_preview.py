"""CPU/FFmpeg tests of diagnostics, independent of the model."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import cv2
import imageio_ffmpeg

spec=importlib.util.spec_from_file_location('debug_preview',Path(__file__).resolve().parents[1]/'face_refine'/'debug_preview.py')
debug=importlib.util.module_from_spec(spec);spec.loader.exec_module(debug)

class DebugPreviewTests(unittest.TestCase):
    def test_colors_and_no_source_mutation(self):
        frame=np.zeros((100,160,3),np.uint8)
        raw=[[10,40,30,60],[70,40,100,80]]
        marked=debug.draw_frame(frame,raw,[(1,raw[1])])
        self.assertEqual(marked[50,10].tolist(),[255,220,0])
        self.assertEqual(marked[60,70].tolist(),[0,255,90])
        self.assertFalse(frame.any())
    def test_peak_counts_not_track_total(self):
        b=[10,40,30,60]
        raw=[[b]*3,[b]*5,[b]*2,[b]*4]
        selected={0:[(1,b),(2,b)],1:[(3,b)],2:[(4,b),(5,b)],3:[(6,b),(7,b),(8,b)]}
        peaks=debug.peak_counts(raw,selected)
        self.assertEqual(peaks,(5,1,3,3))
        self.assertEqual(debug.peak_counts([],{}),(0,None,0,None))
        lines=debug.count_lines(1,4,5,1,peaks)
        self.assertEqual(lines,('Frame 2/4 | YOLO: 5 | Selected: 1','Peak/frame: YOLO 5 | Selected 3','Peak frames: YOLO 2 | Selected 4'))
        frame=np.zeros((100,320,3),np.uint8)
        marked=debug.draw_frame(frame,[],[],lines=lines)
        self.assertTrue(marked[:60].any())
        self.assertFalse(frame.any())

    def test_real_ffmpeg_and_cancel(self):
        frames=np.zeros((4,100,160,3),np.uint8)
        raw=[[[10,40,30,60],[70,40,100,80]] for _ in frames]
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'debug.mp4';log=Path(tmp)/'debug.log'
            debug.write_preview(ffmpeg,frames,raw,{0:[(1,raw[0][1])]},24,path,log,lambda:None)
            decoded=subprocess.check_output([ffmpeg,'-v','error','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-'])
            self.assertEqual(len(decoded),frames.nbytes)
            self.assertFalse(frames.any())
            a=np.frombuffer(decoded,np.uint8).reshape(frames.shape)
            self.assertGreater(a[0,55:75,69:72,1].max(),160)
            def stop():raise RuntimeError('cancelled')
            with self.assertRaisesRegex(RuntimeError,'cancelled'):
                debug.write_preview(ffmpeg,frames,raw,{},24,path,log,stop)
            self.assertFalse(path.exists())
