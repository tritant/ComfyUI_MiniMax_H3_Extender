"""Auto Tone: exactly one color grade per clip unless the user invalidates it."""
import ast
import math
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
FL2VA = (ROOT / "fl2va_engine.py").read_text(encoding="utf-8")


def isolated_color_functions():
    tree = ast.parse(SOURCE)
    needed = {
        '_final_grade_locked', '_unlock_invalidated_final_grade',
        '_per_clip_auto_strength', '_final_segment_cache_meta_matches',
        '_ensure_ref2va_final_segment_cache',
    }
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in needed]
    assert len(functions) == len(needed)
    ns = {
        'Path': Path,
        'math': math,
        'FULL_BATCH_FINAL_CACHE_VERSION': 4,
        '_normalize_color_adjustment': lambda x=None: dict(x or {'contrast':100.0,'saturation':100.0,'brightness':100.0}),
        '_color_is_neutral': lambda x: all(float(v) == 100.0 for v in x.values()),
        '_color_adjustment_signature': lambda x: f'signature-{x.get("contrast",100)}',
        'normalize_full_batch_export_profile': lambda x: dict(x or {'codec':'H.264'}),
        '_full_batch_export_profile_signature': lambda x: 'profile',
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<isolated-color-lock>', 'exec'), ns)
    return ns


class ImmutableGradeTests(unittest.TestCase):
    def test_frozen_tail_reused_without_decode_even_when_auto_toggled(self):
        ns = isolated_color_functions()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'ref2va_0000.mp4'
            contents = b'stable compressed video packets' * 100
            p.write_bytes(contents)
            desc = {
                'final_video_cache_version': 4,
                'final_video_auto_tone': True,
                'final_video_auto_strength': 100.0,
                'final_video_color_signature': 'signature-100',
                'final_video_codec': 'H.264',
            }
            manifest = {'segments':[desc.copy()]}
            ns['_ref2va_final_segment_cache_path'] = lambda *_args: p
            ns['_render_one_final_video_segment'] = lambda *_a, **_kw: self.fail('VAE decode must never happen')
            ns['_encode_final_segment_video'] = lambda *_a, **_kw: self.fail('Must never re-encode')
            for on, strength in [(True,0.),(False,200.),(True,200.)]:
                returned, path, decoded = ns['_ensure_ref2va_final_segment_cache'](
                    Path(td), Path(td)/'manifest.json', manifest, 0, None, 24, '',
                    {'codec':'H.264'}, auto_tone=on, auto_tone_strength=strength,
                )
                self.assertIs(returned,manifest)
                self.assertEqual(path,p)
                self.assertFalse(decoded)
                self.assertEqual(p.read_bytes(),contents)
                self.assertEqual(manifest['segments'][0],desc)

    def test_neutral_first_encode_can_receive_first_auto_tone(self):
        ns = isolated_color_functions()
        neutral = {'final_video_cache_version':4,'final_video_auto_tone':False,
                   'color_adjustment':{'contrast':100.,'saturation':100.,'brightness':100.}}
        self.assertFalse(ns['_final_grade_locked'](neutral))
        graded = {**neutral,'final_video_auto_tone':True,'final_video_auto_strength':0.}
        self.assertTrue(ns['_final_grade_locked'](graded))
        self.assertEqual(ns['_per_clip_auto_strength'](graded,200.,is_target_clip=True),0.)

    def test_manual_grade_also_stays_frozen(self):
        ns = isolated_color_functions()
        desc = {'final_video_cache_version':4,'final_video_auto_tone':False,
                'color_adjustment':{'contrast':90.,'brightness':100.,'saturation':100.},
                'final_video_color_signature':'signature-90.0'}
        self.assertTrue(ns['_final_grade_locked'](desc))
        self.assertFalse(ns['_final_grade_locked']({**desc,'final_video_color_signature':'signature-100'}))

    def test_only_explicit_invalidation_unlocks_target_grade(self):
        ns = isolated_color_functions()
        a = {'final_video_cache_version':4,'final_video_auto_tone':True,'final_video_auto_strength':100.}
        b = a.copy()
        ns['_unlock_invalidated_final_grade'](b)
        self.assertTrue(ns['_final_grade_locked'](a))
        self.assertFalse(ns['_final_grade_locked'](b))
        self.assertTrue(b['final_video_dirty'])
        self.assertEqual(a['final_video_auto_strength'],100.)
        self.assertNotIn('final_video_auto_strength',b)

    def test_fl2va_tagger_does_not_mutate_existing_grade(self):
        import types
        tree = ast.parse(FL2VA)
        fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_tag_fl2va_final_segment_cache')
        fn.body=[n for n in fn.body if not isinstance(n,ast.ImportFrom)]
        ns={'d':types.SimpleNamespace(_final_grade_locked=lambda item: bool(item.get('final_video_cache_version'))),
            'time':types.SimpleNamespace(time=lambda:0)}
        exec(compile(ast.Module(body=[fn],type_ignores=[]), '<fl2va-tagger>', 'exec'),ns)
        grade = {'clip_id':'clip-A','final_video_cache_version':4,'final_video_auto_tone':True,'final_video_auto_strength':80.}
        manifest = {'segments':[grade]}
        returned = ns['_tag_fl2va_final_segment_cache']('ignored',manifest,'clip-A',{}, {},50,
                                                        auto_tone=True, auto_tone_strength=200.)
        self.assertIs(returned,manifest)
        self.assertIs(returned['segments'][0],grade)
        self.assertEqual(grade['final_video_auto_strength'],80.)


if __name__=='__main__':
    unittest.main()
