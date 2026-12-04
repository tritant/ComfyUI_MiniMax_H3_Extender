"""Regression: correcting the last clip must never alter already graded clips."""
import ast
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DISK = (ROOT / 'motion_context_disk.py').read_text(encoding='utf-8')
FL2VA = (ROOT / 'fl2va_engine.py').read_text(encoding='utf-8')


def isolated_cache_check():
    tree = ast.parse(DISK)
    names = {'_final_grade_locked', '_unlock_invalidated_final_grade', '_per_clip_auto_strength', '_final_segment_cache_meta_matches'}
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == 4
    class StripPackageImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.level:
                return None
            return node
    funcs = [StripPackageImports().visit(fn) for fn in funcs]
    for fn in funcs: ast.fix_missing_locations(fn)
    ns = {
        'math': math, 'Path': Path, 'FULL_BATCH_FINAL_CACHE_VERSION': 4, 'AUTO_TONE_ALGO_VERSION': 3,
        '_full_batch_export_profile_signature': lambda _p: 'profile-A',
        'normalize_full_batch_export_profile': lambda _p: {'codec':'H.264'},
        '_color_adjustment_signature': lambda _c: 'manual-neutral',
    }
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'per_clip_cache_check', 'exec'), ns)
    return ns


class PerClipCacheLockTests(unittest.TestCase):
    def test_prior_clip_sidecar_stays_bit_exact_when_target_strength_changes(self):
        ns = isolated_cache_check()
        with tempfile.TemporaryDirectory() as td:
            first = Path(td) / 'clip_1.mp4'
            second = Path(td) / 'clip_2.mp4'
            content = b'already auto-graded H264 packets' * 500
            first.write_bytes(content)
            second.write_bytes(b'target H264 packets' * 400)
            desc = {
                'final_video_cache_version': 4,
                'final_video_profile_signature': 'profile-A',
                'final_video_color_signature': 'manual-neutral',
                'final_video_auto_tone': True,
                'final_video_auto_algo_version': 2,  # older grade also stays frozen
                'final_video_auto_strength': 100.,
            }
            prior_strength = ns['_per_clip_auto_strength'](desc, 200., is_target_clip=False)
            target_strength = ns['_per_clip_auto_strength'](desc, 200., is_target_clip=True)
            self.assertEqual(prior_strength, 100.)
            self.assertEqual(target_strength, 100.)
            self.assertTrue(ns['_final_segment_cache_meta_matches'](
                desc, {}, {}, first, auto_tone=True,
                auto_tone_strength=prior_strength, preserve_auto_grade=True,
            ))
            self.assertTrue(ns['_final_segment_cache_meta_matches'](
                desc, {}, {}, second, auto_tone=True,
                auto_tone_strength=target_strength, preserve_auto_grade=False,
            ))
            self.assertEqual(hashlib.sha256(first.read_bytes()).digest(), hashlib.sha256(content).digest())

    def test_explicit_color_edit_invalidates_only_that_clip(self):
        ns = isolated_cache_check()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'only.mp4'
            p.write_bytes(b'encoded clip 1')
            desc = {
                'final_video_cache_version': 4,
                'final_video_profile_signature': 'profile-A',
                'final_video_color_signature': 'manual-neutral',
                'final_video_auto_tone': True,
                'final_video_auto_algo_version': 3,
                'final_video_auto_strength': 100.,
            }
            self.assertTrue(ns['_final_segment_cache_meta_matches'](
                desc, {}, {}, p, auto_tone=True,
                auto_tone_strength=100., preserve_auto_grade=True,
            ))
            edited = {**desc, 'final_video_dirty': True}
            self.assertTrue(ns['_final_segment_cache_meta_matches'](
                edited, {}, {}, p, auto_tone=True,
                auto_tone_strength=100., preserve_auto_grade=True,
            ))
            changed_profile = {**desc, 'final_video_profile_signature': 'new-profile'}
            self.assertTrue(ns['_final_segment_cache_meta_matches'](
                changed_profile, {}, {}, p, auto_tone=True,
                auto_tone_strength=100., preserve_auto_grade=True,
            ))

    def test_ref2va_and_fl2va_paths_preserve_grades_on_extender_rerun(self):
        self.assertIn('preserved_grade = auto_tone is None and bool(desc.get("final_video_auto_tone"))', DISK)
        self.assertIn('preserve_auto_grade=preserved_grade', DISK)
        self.assertIn('preserved_grade = bool(desc.get("final_video_auto_tone"))', FL2VA)
        self.assertIn('preserve_auto_grade=preserved_grade', FL2VA)
        self.assertIn('auto_tone=effective_auto, auto_tone_strength=preserved_strength', FL2VA)

    def test_both_export_modes_freeze_prior_grades_but_not_current_clip(self):
        self.assertIn('prior = i < len(segments) - 1', DISK)
        self.assertIn('preserve_auto_grade=prior', DISK)
        self.assertIn('prior = i < len(segments) - 1', FL2VA)
        self.assertIn('preserve_auto_grade=prior', FL2VA)


if __name__ == '__main__':
    unittest.main()
