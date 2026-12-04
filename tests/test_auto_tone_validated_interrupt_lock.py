"""Regression: Validated and COMPUTED-after-Interrupt are both immutable grades.

A clip that was never Auto Tone graded is STILL frozen as soon as it is
validated or marked COMPUTED by Full Batch. This is independent of the
presence of a final_video_auto_tone sidecar flag.
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'motion_context_disk.py').read_text(encoding='utf-8')
FL2VA = (ROOT / 'fl2va_engine.py').read_text(encoding='utf-8')
EXTENDER = (ROOT / 'extender.py').read_text(encoding='utf-8')


def extract(source, names, namespace):
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names), names
    class StripRelativeImports(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            return None if node.level else node
    nodes = [StripRelativeImports().visit(node) for node in nodes]
    for node in nodes: ast.fix_missing_locations(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'isolated', 'exec'), namespace)
    return namespace


def color_namespace():
    norm = lambda v=None: dict(v or {'contrast':100., 'saturation':100., 'brightness':100.})
    namespace = dict(
        Path=Path, os=os, math=math, time=types.SimpleNamespace(time=lambda: 5.0),
        uuid=types.SimpleNamespace(uuid4=lambda: types.SimpleNamespace(hex='deadbeef00112233')),
        _LOG=types.SimpleNamespace(info=lambda *_: None),
        _normalize_color_adjustment=norm,
        _color_is_neutral=lambda a: all(float(x)==100.0 for x in a.values()),
        _color_adjustment_signature=lambda a: 'signature-' + str(a.get('contrast', 100)),
        normalize_full_batch_export_profile=lambda a: {'codec':'H.264', 'crf':17, 'preset':'fast'},
        _full_batch_export_profile_signature=lambda a: 'profile-1',
        FULL_BATCH_FINAL_CACHE_VERSION=4,
    )
    return extract(SOURCE, {
        '_final_grade_locked', '_unlock_invalidated_final_grade',
        '_final_segment_cache_meta_matches', '_ensure_ref2va_final_segment_cache',
    }, namespace)


class ValidatedAndInterruptedComputedTests(unittest.TestCase):
    def test_states_frozen_even_if_never_color_corrected(self):
        ns=color_namespace()
        for state in ({'validated':True}, {'computed':True}, {'validated':True,'computed':False}):
            with self.subTest(state=state):
                neutral={**state, 'color_adjustment':ns['_normalize_color_adjustment']()}
                self.assertTrue(ns['_final_grade_locked'](neutral))
                self.assertTrue(ns['_final_grade_locked']({**neutral,'final_video_cache_version':4,
                    'final_video_auto_tone':False}))
        self.assertFalse(ns['_final_grade_locked']({'validated':False,'computed':False}))
        self.assertTrue(ns['_final_grade_locked']({'final_video_state_locked':True}))

    def test_both_states_reuse_neutral_mp4_bit_exact_with_auto_enabled(self):
        ns=color_namespace()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'frozen.mp4'
            old=b'bit-exact encoded H264 packets\x00'*512
            p.write_bytes(old)
            ns['_ref2va_final_segment_cache_path']=lambda *_:p
            ns['_render_one_final_video_segment']=lambda *_a,**_k:self.fail('No VAE decode permitted')
            ns['_encode_final_segment_video']=lambda *_a,**_k:self.fail('No re-encode permitted')
            for state in ({'validated':True}, {'computed':True}):
                with self.subTest(state=state):
                    desc={**state,'final_video_cache_version':4,'final_video_codec':'H.264',
                        'final_video_auto_tone':False,'color_adjustment':ns['_normalize_color_adjustment']()}
                    manifest={'segments':[desc]}
                    for strength in (0.,100.,200.):
                        returned,path,decoded=ns['_ensure_ref2va_final_segment_cache'](
                            p, Path(td)/'manifest.json',manifest,0,None,24.,'ffmpeg',
                            {'codec':'H.264'},auto_tone=True,auto_tone_strength=strength,
                        )
                        self.assertIs(returned,manifest)
                        self.assertEqual(path,p)
                        self.assertFalse(decoded)
                        self.assertEqual(p.read_bytes(),old)

    def test_legacy_computed_without_metadata_keeps_existing_file(self):
        ns=color_namespace()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'legacy-final.mp4'; p.write_bytes(b'legacy sidecar'*128)
            ns['_ref2va_final_segment_cache_path']=lambda *_:p
            ns['_render_one_final_video_segment']=lambda *_a,**_k:self.fail('Never decode prior checkpoint')
            manifest={'segments':[{'computed':True,'color_adjustment':ns['_normalize_color_adjustment']()}]}
            for strength in (0.,100.,200.):
                ns['_ensure_ref2va_final_segment_cache'](
                    p,Path(td)/'manifest.json',manifest,0,None,24.,'ffmpeg',
                    {'codec':'H.264'},auto_tone=True,auto_tone_strength=strength,
                )
            self.assertEqual(p.read_bytes(),b'legacy sidecar'*128)

    def test_legacy_computed_missing_final_can_only_get_neutral_first_encode(self):
        ns=color_namespace()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'first-export.mp4'; seen=[]
            ns['_ref2va_final_segment_cache_path']=lambda *_:p
            ns['_render_one_final_video_segment']=lambda *_a,**_kw:('decoded-original',0)
            def encode(_ffmpeg, video, _fps, temp, _token, _profile, adjustment):
                seen.append(adjustment.copy());temp.write_bytes(b'neutral encode')
            ns['_encode_final_segment_video']=encode
            ns['_tag_ref2va_final_segment_cache']=lambda _path,manifest,*a,**kw:(manifest,manifest['segments'][0])
            manifest={'segments':[{'computed':True,'color_adjustment':ns['_normalize_color_adjustment']()}]}
            ns['_ensure_ref2va_final_segment_cache'](
                p,Path(td)/'manifest.json',manifest,0,None,24.,'ffmpeg',
                {'codec':'H.264'},auto_tone=True,auto_tone_strength=200.,
            )
            self.assertEqual(len(seen),1)
            self.assertTrue(ns['_color_is_neutral'](seen[0]))
            self.assertEqual(p.read_bytes(),b'neutral encode')
            ns['_render_one_final_video_segment']=lambda *_a,**_kw:self.fail('Second export must be cached')
            ns['_ensure_ref2va_final_segment_cache'](
                p,Path(td)/'manifest.json',manifest,0,None,24.,'ffmpeg',
                {'codec':'H.264'},auto_tone=True,auto_tone_strength=0.,
            )
            self.assertEqual(len(seen),1)

    def test_legacy_validated_or_computed_manual_without_sidecar_is_not_graded(self):
        ns=color_namespace()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'missing-final.mp4'
            ns['_ref2va_final_segment_cache_path']=lambda *_:p
            ns['_render_one_final_video_segment']=lambda *_a,**_k:self.fail('Do not VAE decode to recolor frozen clip')
            for state in ({'validated':True}, {'computed':True}):
                with self.subTest(state=state):
                    manifest={'segments':[{**state,'color_adjustment':{
                        'contrast':80.,'saturation':100.,'brightness':100.,
                    }}]}
                    with self.assertRaisesRegex(RuntimeError,'cannot receive a first manual grade'):
                        ns['_ensure_ref2va_final_segment_cache'](
                            p,Path(td)/'manifest.json',manifest,0,None,24.,'ffmpeg',
                            {'codec':'H.264'},auto_tone=True,auto_tone_strength=200.,
                        )
                    self.assertFalse(p.exists())

    def test_explicit_invalidation_releases_lock(self):
        ns=color_namespace()
        desc={'validated':True,'computed':False,'final_video_cache_version':4,
              'final_video_auto_tone':True}
        self.assertTrue(ns['_final_grade_locked'](desc))
        # The actual user invalidation route unchecks validated, consumes
        # COMPUTED, and releases ONLY the selected final-grade identity.
        desc['validated']=False;desc.pop('computed',None)
        ns['_unlock_invalidated_final_grade'](desc)
        self.assertFalse(ns['_final_grade_locked'](desc))

    def test_first_batch_reads_auto_from_downstream_finaldecode_without_sampling_changes(self):
        ns={'_literal_prompt_value':lambda value,default:default if value is None else value,
            'math':math}
        extract(EXTENDER, {'_final_decode_auto_tone_from_prompt'}, ns)
        graph={
            'ext':{'class_type':'MiniMaxH3Extender','inputs':{}},
            'final':{'class_type':'MiniMaxH3MotionContextDiskFinalDecode',
                     'inputs':{'cache':['ext',0],'auto_tone_final':True,'auto_tone_strength':160.}},
        }
        self.assertEqual(ns['_final_decode_auto_tone_from_prompt'](graph,'ext'),(True,160.))
        graph['final']['inputs']['auto_tone_strength']=''
        self.assertEqual(ns['_final_decode_auto_tone_from_prompt'](graph,'ext'),(True,100.))
        graph['final']['inputs']['auto_tone_final']=False
        self.assertEqual(ns['_final_decode_auto_tone_from_prompt'](graph,'ext'),(False,100.))
        self.assertIn('allow_initial_grade=True',EXTENDER)
        self.assertIn('allow_initial_grade=True', (ROOT/'ref2va_independent.py').read_text())
        self.assertNotIn('auto_tone', (ROOT/'motion_context_ram.py').read_text())

    def test_interrupt_checkpoint_preserves_computed_state_and_lock(self):
        ns={'time':types.SimpleNamespace(time=lambda:1.),
            '_write_json_atomic':lambda *_args:None}
        extract(EXTENDER, {'_interrupt_batch_checkpoint'},ns)
        m={'segments':[{'computed':True,'validated':False,'final_video_state_locked':True}]}
        interrupted=ns['_interrupt_batch_checkpoint']('dummy',m,1,3)
        self.assertTrue(interrupted['batch_interrupted'])
        self.assertEqual(interrupted['batch_snapshot_count'],1)
        self.assertTrue(interrupted['segments'][0]['computed'])
        self.assertTrue(interrupted['segments'][0]['final_video_state_locked'])
        self.assertTrue(color_namespace()['_final_grade_locked'](interrupted['segments'][0]))

    def test_computed_checkpoint_remains_frozen_after_batch_finish_or_mode_switch(self):
        # Existing generation logic clears temporary COMPUTED markers when the
        # interrupted batch finishes, or the user switches run modes. The
        # permanent color-lock marker must survive both paths independently.
        emitted=[]
        ns={'time':types.SimpleNamespace(time=lambda:1.),
            '_write_json_atomic':lambda _path,manifest:emitted.append(manifest.copy())}
        extract(EXTENDER, {'_finish_batch_checkpoint','_begin_batch_checkpoint'}, ns)
        locks=color_namespace()
        m={'segments':[{'computed':True,'validated':False,'final_video_auto_tone':False}],
           'batch_interrupted':True,'batch_in_progress':False}
        finished=ns['_finish_batch_checkpoint']('dummy',m)
        self.assertNotIn('computed',finished['segments'][0])
        self.assertTrue(finished['segments'][0]['final_video_state_locked'])
        self.assertTrue(locks['_final_grade_locked'](finished['segments'][0]))
        switched,_=ns['_begin_batch_checkpoint']('dummy',m,'clip_by_clip')
        self.assertNotIn('computed',switched['segments'][0])
        self.assertTrue(switched['segments'][0]['final_video_state_locked'])
        self.assertTrue(locks['_final_grade_locked'](switched['segments'][0]))
        # It only unlocks when the explicit user invalidation clears the flag.
        candidate=dict(switched['segments'][0])
        locks['_unlock_invalidated_final_grade'](candidate)
        self.assertFalse(locks['_final_grade_locked'](candidate))

    def test_fl2va_tagger_never_overwrites_completed_checkpoint(self):
        ns={'AUTO_TONE_ALGO_VERSION':3,'d':types.SimpleNamespace(
            _final_grade_locked=lambda desc: bool(desc.get('computed') or desc.get('validated') or desc.get('final_video_cache_version')),
            FULL_BATCH_FINAL_CACHE_VERSION=4,
            _full_batch_export_profile_signature=lambda x:'prof',
            _color_adjustment_signature=lambda x:'neutral',
            normalize_full_batch_export_profile=lambda x:{'codec':'H.264'},
            _normalize_color_adjustment=lambda x:x,
            _write_json_atomic=lambda *_:None,
        ),'time':types.SimpleNamespace(time=lambda:1.)}
        extract(FL2VA, {'_tag_fl2va_final_segment_cache'},ns)
        desc={'clip_id':'c1','computed':True,'final_video_cache_version':4,
              'final_video_auto_tone':False}
        manifest={'segments':[desc]}
        updated=ns['_tag_fl2va_final_segment_cache']('dummy',manifest,'c1',{}, {},100,
             auto_tone=True,auto_tone_strength=200.)
        self.assertIs(updated,manifest)
        self.assertFalse(desc['final_video_auto_tone'])
        # By contrast, the same initial Full-Batch generation transaction may
        # write its first correction before that COMPUTED checkpoint is reused.
        fresh={'segments':[{'clip_id':'c1','computed':True}]}
        updated=ns['_tag_fl2va_final_segment_cache']('dummy',fresh,'c1',{}, {},100,
             auto_tone=True,auto_tone_strength=125.,allow_initial_grade=True)
        self.assertTrue(updated['segments'][0]['final_video_auto_tone'])
        self.assertEqual(updated['segments'][0]['final_video_auto_strength'],125.)


if __name__=='__main__':
    unittest.main()
