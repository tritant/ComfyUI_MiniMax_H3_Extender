"""Auto Tone v5: Photoshop-like levels/contrast decisions and export invariants."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

P = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('h3_auto_tone_v5', P / 'auto_tone.py')
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)


def gradient(lo, hi, gamma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:108, 0:192]
    base = np.clip(xx/192*.6 + yy/108*.4 + rng.normal(0, .06, (108, 192)), 0, 1) ** gamma
    y = lo + (hi-lo)*base
    return np.clip(np.rint(np.stack([y]*3, -1)*255), 0, 255).astype(np.uint8)


def curve_fn(adj):
    pts = np.array(adj.get('auto_curve', [[0, 0], [1, 1]]), dtype=float)
    return lambda x: np.interp(x, pts[:, 0], pts[:, 1])


class AutoToneAdaptiveTests(unittest.TestCase):
    def test_strength_zero_is_exactly_neutral(self):
        ms = [auto._frame_metrics(gradient(.3, .7))]*8
        self.assertEqual(auto._auto_adjustment_from_frames(ms, 0), auto._NEUTRAL)

    def test_hazy_clip_is_expanded_like_auto_contrast(self):
        ms = [auto._frame_metrics(gradient(.30, .70))]*8
        a100 = auto._auto_adjustment_from_frames(ms, 100)
        a200 = auto._auto_adjustment_from_frames(ms, 200)
        self.assertGreater(a100['contrast'], 115)
        self.assertGreater(a200['contrast'], a100['contrast'])
        f = curve_fn(a100)
        self.assertLess(f(.30), .27)       # black point pulled down
        self.assertGreater(f(.70), .73)    # white point pushed up

    def test_low_key_night_is_lifted_but_stays_dark(self):
        ms = [auto._frame_metrics(gradient(0., .30, 1.5))]*8
        adj = auto._auto_adjustment_from_frames(ms, 100)
        med = ms[0]['p50']
        self.assertGreaterEqual(curve_fn(adj)(med), med)
        self.assertLess(curve_fn(adj)(med), .25)

    def test_brief_bright_flash_does_not_drive_whole_clip(self):
        normal = gradient(.25, .75)
        flash = np.full_like(normal, 250)
        base = auto._auto_adjustment_from_frames([auto._frame_metrics(normal)]*10)
        mixed = auto._auto_adjustment_from_frames([auto._frame_metrics(normal)]*9
                                                  + [auto._frame_metrics(flash)])
        f, g = curve_fn(base), curve_fn(mixed)
        for x in (.3, .5, .7):
            self.assertAlmostEqual(float(f(x)), float(g(x)), delta=.06)

    def test_decisions_are_continuous_between_similar_clips(self):
        # No hard thresholds: two nearly identical clips -> nearly identical grade.
        a = auto._auto_adjustment_from_frames([auto._frame_metrics(gradient(.10, .80))]*8)
        b = auto._auto_adjustment_from_frames([auto._frame_metrics(gradient(.11, .81))]*8)
        f, g = curve_fn(a), curve_fn(b)
        self.assertLess(max(abs(float(f(x)-g(x))) for x in np.linspace(0, 1, 21)), .03)

    def test_oversaturated_flat_colour_is_desaturated(self):
        rgb = np.empty((108, 192, 3), dtype=np.uint8)
        rgb[:, :, :] = (220, 40, 25)
        output = auto._auto_adjustment_from_frames([auto._frame_metrics(rgb)]*8)
        self.assertLess(output['saturation'], 100)

    def test_colour_balance_and_hue_are_never_changed(self):
        # Only contrast, brightness and saturation are corrected: a hazy clip
        # with a green tint and skin keeps every pixel's colour ratios.
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        base = gradient(.30, .70).astype(np.float32) / 255.
        rgb = np.clip(base * np.array([.92, 1.06, .92]), 0, 1)
        rgb[40:70, 80:120] = np.clip(base[40:70, 80:120] * np.array([1.10, .86, .72]), 0, 1)  # skin
        u8 = np.rint(rgb * 255).astype(np.uint8)
        adj = auto._auto_adjustment_from_frames([auto._frame_metrics(u8)] * 8)
        self.assertIn('auto_curve', adj)                 # it is a clip to correct
        self.assertNotIn('auto_rgb_curves', adj)
        self.assertNotIn('auto_rgb_gains', adj)
        x = torch.from_numpy(u8.astype(np.float32) / 255.)
        out = auto.grade_frames(x[None], dict(adj, saturation=100.))[0]
        # hue = direction of the colour, (R-G)/(R-B): unchanged everywhere
        ok = ((out.amax(-1) < .99) & (x.amax(-1) < .99) & (x.amin(-1) > .02)
              & ((x[..., 0] - x[..., 2]).abs() > .03))
        hue_in = ((x[..., 0] - x[..., 1]) / (x[..., 0] - x[..., 2]))[ok]
        hue_out = ((out[..., 0] - out[..., 1]) / (out[..., 0] - out[..., 2]))[ok]
        self.assertLess(float((hue_out - hue_in).abs().max()), .01)

    def test_stronger_setting_respects_hard_limits(self):
        frame = np.empty((108, 192, 3), dtype=np.uint8)
        frame[:, :96] = 3
        frame[:, 96:] = 252
        output = auto._auto_adjustment_from_frames([auto._frame_metrics(frame)]*8, 200)
        self.assertGreaterEqual(output['contrast'], 60)
        self.assertLessEqual(output['contrast'], 180)
        self.assertGreaterEqual(output['saturation'], 72)
        self.assertLessEqual(output['saturation'], 117)

    def test_new_strength_is_optional_and_cached(self):
        text = (P / 'motion_context_disk.py').read_text()
        self.assertIn('"auto_tone_strength": ("FLOAT", {"default": 100.0', text)
        self.assertIn('"final_video_auto_algo_version"', text)
        self.assertIn('"final_video_auto_strength"', text)
        self.assertIn('auto_tone_strength=auto_tone_strength', text)
        engine = (P / 'fl2va_engine.py').read_text()
        self.assertIn('final_auto_tone_strength=clip_strength', engine)
        self.assertIn('"final_video_auto_algo_version"', engine)

    def test_correct_warm_clip_is_left_almost_untouched(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[0:108, 0:192]
        y = np.clip(.04 + .9 * (xx / 192 * .6 + yy / 108 * .4) + rng.normal(0, .05, (108, 192)), 0, 1)
        def run(cast):
            rgb = np.clip(np.stack([y * cast[0], y * cast[1], y * cast[2]], -1), 0, 1).astype(np.float32)
            t = torch.from_numpy(np.repeat(rgb[None], 6, 0))
            out = auto.grade_frames(t[:1], auto.analyze_decoded_clip(t, 4, 100))[0].numpy()
            drift = (out[..., 0] - out[..., 2]).mean() - (rgb[..., 0] - rgb[..., 2]).mean()
            return float(np.abs(out - rgb).mean()) * 255, float(drift) * 255
        for cast in ((1., 1., 1.), (1.04, .98, .90), (.95, 1., 1.06)):  # correct clips
            diff, drift = run(cast)
            self.assertLess(diff, 1.5, cast)
            self.assertLess(abs(drift), 1.5, cast)
        diff, drift = run((1.08, .97, .82))  # strong amber look: mild, never redder
        self.assertLess(diff, 3.)
        self.assertLessEqual(drift, .5)
        self.assertGreater(drift, -5.)

    def test_luma_curve_adds_contrast_without_saturation_boost(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        rgb = torch.tensor([[[.70, .45, .35], [.40, .30, .25]]])
        adj = {'auto_curve': [[0, 0], [.25, .15], [.5, .5], [.75, .85], [1, 1]],
               'auto_curve_mode': 'luma', 'saturation': 100.}
        out = auto.grade_frames(rgb, adj)
        sat = lambda x: (x.amax(-1) - x.amin(-1)) / x.amax(-1)
        self.assertTrue(torch.allclose(sat(out), sat(rgb), atol=2e-3))
        legacy = auto.grade_frames(rgb, {k: v for k, v in adj.items() if k != 'auto_curve_mode'})
        self.assertGreater(float(sat(legacy).mean()), float(sat(rgb).mean()) + .02)

    def test_algorithm_version_is_bumped(self):
        self.assertEqual(auto.AUTO_TONE_ALGO_VERSION, 12)

    def test_good_ai_clip_from_field_report_is_not_corrected(self):
        # Statistics of a reported good clip (bright high-key room, soft
        # filmic blacks): it must not be touched at all.
        st = {'b0': .089, 'q05': .26, 'q25': .497, 'q50': .66, 'q75': .844,
              'q95': .938, 'w0': .968, 'lo_clip': 0., 'hi_clip': 0.}
        self.assertEqual(auto._clip_need(st), 0.)
        tone, _ = auto._tone_model(st, 100)
        self.assertTrue(auto._is_identity(tone))
        self.assertFalse(hasattr(auto, '_neutral_gammas'))   # no white balance at all

    def test_blocked_dark_room_opens_shadows_without_brightening_skin(self):
        # Statistics of a reported dark interior: 23 % blocked-up blacks, harsh
        # contrast, no clipped highlights -> open the shadows, relieve the
        # contrast, keep mid/high tones (skin) where they are.
        st = {'b0': 0., 'q05': .001, 'q25': .025, 'q50': .159, 'q75': .533,
              'q95': .789, 'w0': .907, 'lo_clip': .234, 'hi_clip': 0.}
        needs = auto._clip_needs(st)
        self.assertEqual(needs['crushed'], 1.)
        self.assertEqual(needs['under'], 0.)
        tone, _ = auto._tone_model(st, 100)
        self.assertGreater(tone.toe, .2)
        self.assertLess(tone.s_amount, 0.)
        self.assertAlmostEqual(tone.gamma, 1.)            # no global exposure lift
        self.assertGreater(tone(.06), .09)                # shadows opened
        self.assertLess(abs(tone(.55) - .55), .03)        # skin-level tones kept
        self.assertLessEqual(tone(.75), .75)              # highlights softened, never brighter
        self.assertLessEqual(tone(.9), .9)
        self.assertEqual(tone(0.), 0.)
        self.assertGreater(auto._clip_needs(dict(st, hi_clip=.08))['burnt'], .4)

    def test_brightening_does_not_turn_warm_shadows_red(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        dark_hair = torch.tensor([[[.25, .12, .08]]])
        lift = {'auto_curve': [[0, 0], [.1, .2], [.3, .42], [1, 1]],
                'auto_curve_mode': 'luma', 'saturation': 100.}
        old = auto.grade_frames(dark_hair, lift)                         # v6-v9 baked grades
        new = auto.grade_frames(dark_hair, dict(lift, auto_chroma_exp=.35))
        chroma = lambda x: float(x.amax(-1) - x.amin(-1))
        self.assertGreater(chroma(old), chroma(dark_hair) * 1.4)        # legacy rendering kept
        self.assertLess(chroma(new), chroma(dark_hair) * 1.25)
        hue = lambda x: float((x[..., 0] - x[..., 1]) / (x[..., 0] - x[..., 2]))
        self.assertAlmostEqual(hue(new), hue(dark_hair), places=3)       # hue unchanged

    def test_oversaturated_burnt_orange_clip_is_firmly_desaturated(self):
        # Measured on a reported over-processed clip: mean saturation .595,
        # 90th percentile .947 -> firm reduction; a good clip (.287) is left alone.
        base = {'p01': 0., 'p05': 0., 'p10': .01, 'p25': .25, 'p50': .45, 'p75': .62,
                'p90': .75, 'p95': .82, 'p99': .9, 'blacks': 0., 'whites': 0., 'edge': 0.}
        def sat_for(mean, high):
            return auto._auto_adjustment_from_frames([dict(base, sat_mean=mean, sat_high=high)] * 6, 100)['saturation']
        self.assertLessEqual(sat_for(.595, .947), 80.)
        self.assertGreater(sat_for(.595, .947), 60.)
        self.assertEqual(sat_for(.287, .55), 100.)

if __name__ == '__main__':
    unittest.main()
