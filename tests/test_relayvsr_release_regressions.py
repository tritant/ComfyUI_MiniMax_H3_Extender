"""GPU-independent release regressions for RelayVSR cache and project handling."""
import ast
import copy
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest

from test_relayvsr_final import load_relay

ROOT = Path(__file__).resolve().parents[1]


def extract_function(name, filename, globals_dict):
    tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
    found = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    exec(compile(ast.Module(body=[found], type_ignores=[]), filename, 'exec'), globals_dict)
    return globals_dict[name]


class H3BindingRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.relay = load_relay()
        self.data = self.root / 'chain.h3cache'
        self.data.write_bytes(b'one stable latent segment')
        self.movie = self.root / 'movie.mp4'
        self.movie.write_bytes(b'actual H3 final video')
        self.upscaled = self.root / 'chain.relayvsr_x2.mp4'
        self.upscaled.write_bytes(b'upscaled video with audio')
        self.sidecar = self.root / 'chain.relayvsr_x2.json'
        self.manifest = {
            'fps': 24, 'sequence_mode': 'ref2va', 'geometry': {'video_w': 64, 'video_h': 42},
            'segments': [{'clip_id': 'a', 'frames': 24, 'generation_seed': 42,
                          'color_adjustment': {'brightness': 100},
                          'video': {'offset': 1, 'nbytes': 22},
                          'audio': {'offset': 23, 'nbytes': 22},
                          'segment_end': 45}],
            'final_frame_count': 24,
        }
        self.state = self.relay._h3_cache_identity(self.data, self.manifest)
        self.sign = {'format': 1,
                     'source_sha256': self.relay._source_digest(self.movie),
                     'detail': .5,
                     'h3_state': self.state,
                     'h3_original_output': str(self.movie)}
        self.sidecar.write_text(json.dumps(self.sign), encoding='utf-8')

    def current(self, manifest=None, **kwargs):
        return self.relay.relay_cache_is_current(
            self.data, manifest if manifest is not None else self.manifest, **kwargs
        )

    def test_valid_relay_and_detail_mismatch(self):
        self.assertTrue(self.current(expected_detail=.5))
        self.assertFalse(self.current(expected_detail=.8))
        self.assertFalse(self.current(expected_detail=0))

    def test_h3_cache_latent_rewrite_invalidates_even_if_size_unchanged(self):
        original = self.data.stat()
        new_bytes = b'Z' + self.data.read_bytes()[1:]
        self.data.write_bytes(new_bytes)
        os.utime(self.data, ns=(original.st_atime_ns, original.st_mtime_ns + 10_000_000))
        self.assertFalse(self.current())

    def test_replacing_the_original_export_invalidates_embedded_relay(self):
        self.movie.write_bytes(b'a different finished H3 video')
        self.assertFalse(self.current())
        # Portable archives intentionally omit original output path; after load
        # the H3 cache identity is authoritative.
        self.assertTrue(self.current(source_check=False))

    def test_project_edits_invalidate_without_running_final_decode(self):
        edited = copy.deepcopy(self.manifest)
        edited['segments'][0]['color_adjustment']['brightness'] = 122
        self.assertFalse(self.current(edited))
        # Validation and project import timestamps alone do not change pixels.
        harmless = copy.deepcopy(self.manifest)
        harmless.update(owner_id='newowner', updated_at=10000000, imported_at=10000000)
        harmless['segments'][0]['validated'] = True
        self.assertTrue(self.current(harmless))

    def test_legacy_cache_without_h3_binding_is_never_packaged(self):
        legacy = dict(self.sign)
        del legacy['h3_state']
        self.sidecar.write_text(json.dumps(legacy), encoding='utf-8')
        self.assertFalse(self.current())

    def test_compaction_only_changes_physical_offsets_not_visible_timeline(self):
        moved = copy.deepcopy(self.manifest)
        moved['segments'][0]['video']['offset'] += 256
        moved['segments'][0]['audio']['offset'] += 256
        moved['segments'][0]['segment_end'] += 512
        self.assertEqual(
            self.relay._h3_semantic_signature(self.manifest),
            self.relay._h3_semantic_signature(moved),
        )
        edited = copy.deepcopy(moved)
        edited['segments'][0]['frames'] += 17
        self.assertNotEqual(
            self.relay._h3_semantic_signature(self.manifest),
            self.relay._h3_semantic_signature(edited),
        )


class AutoSaveOrderingRegressionTests(unittest.TestCase):
    def run_case(self, *, relay_enabled, autosave_enabled, relay_fails, run_mode='full_batch'):
        calls = []
        original = object()
        result = {
            'ui': {'h3_preview_info': [{'mode': 'ref2va_independent_full_batch_incremental', 'preview_frames': 241}]},
            'result': (original, None),
        }
        def finish(result, **kwargs):
            calls.append(('relay', kwargs['enabled']))
            if relay_fails:
                raise RuntimeError('VSR out of memory')
            if kwargs['enabled']:
                result['ui']['h3_relay_video'] = [{'filename': 'upscaled.mp4'}]
                result['result'] = ('upscaled video', None)
            return result
        def save(cache, output_path, final_id, settings, clip_count, frame_count):
            calls.append(('autosave', copy.deepcopy(settings)))
            if not settings or not settings.get('auto_save_project') or cache.get('run_mode') != 'full_batch':
                return {}
            return {'project_autosave_path': str(output_path) + '.ext'}
        ns = {'_finish_with_optional_relay': finish,
              '_maybe_auto_save_project': save,
              '_LOG': logging.getLogger('relay_release_order_test')}
        wrapped = extract_function('_finish_final_decode_and_autosave', 'motion_context_disk.py', ns)
        settings = {'auto_save_project': autosave_enabled, 'relayvsr_x2': relay_enabled, 'relayvsr_detail': 50}
        output = wrapped(
            result, cache={'run_mode': run_mode}, original_path='/my/export.mp4', data_path='/disk/chain.h3cache',
            unique_id='node', fps=24, workflow=None, prompt=None,
            relay_enabled=relay_enabled, relay_requested=relay_enabled,
            relay_detail=50, autosave_settings=settings, clip_count=1, frame_count=241,
        )
        return calls, output, original, settings

    def test_relay_success_then_autosave_in_each_generation_mode(self):
        for mode in ('ref2va_motion_on', 'ref2va_motion_off', 'fl2va'):
            with self.subTest(mode=mode):
                calls, output, _orig, settings = self.run_case(
                    relay_enabled=True, autosave_enabled=True, relay_fails=False
                )
                self.assertEqual([event for event, _ in calls], ['relay', 'autosave'])
                self.assertEqual(output['result'][0], 'upscaled video')
                self.assertEqual(output['ui']['h3_preview_info'][0]['project_autosave_path'], '/my/export.mp4.ext')
                self.assertEqual(settings['relayvsr_x2'], True)

    def test_relay_failure_retains_original_and_still_autosaves_h3(self):
        with self.assertLogs('relay_release_order_test', level='ERROR'):
            calls, output, original, settings = self.run_case(
                relay_enabled=True, autosave_enabled=True, relay_fails=True
            )
        self.assertEqual([event for event, _ in calls], ['relay', 'autosave'])
        self.assertIs(output['result'][0], original)
        info = output['ui']['h3_preview_info'][0]
        self.assertIn('out of memory', info['relayvsr_x2_error'])
        self.assertFalse(calls[-1][1]['relayvsr_cache_allowed'])
        self.assertTrue(settings['relayvsr_x2'])
        self.assertTrue('project_autosave_path' in info)
        self.assertNotIn('h3_relay_video', output['ui'])

    def test_no_autosave_when_disabled_or_in_clip_by_clip(self):
        calls, output, _, _ = self.run_case(relay_enabled=False, autosave_enabled=False, relay_fails=False)
        self.assertNotIn('project_autosave_path', output['ui']['h3_preview_info'][0])
        calls, output, _, _ = self.run_case(
            relay_enabled=True, autosave_enabled=True, relay_fails=False, run_mode='clip_by_clip'
        )
        self.assertNotIn('project_autosave_path', output['ui']['h3_preview_info'][0])


if __name__ == '__main__':
    unittest.main()
