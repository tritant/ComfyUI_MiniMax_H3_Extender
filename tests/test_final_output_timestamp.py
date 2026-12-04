"""CPU-only regression tests for unique persistent Final Decode filenames."""
import ast
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
import uuid
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


class FinalOutputTimestamp(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((ROOT / 'motion_context_disk.py').read_text(encoding='utf-8'))
        names = {'_safe_name', '_next_output_path', '_replace_output_from_preview', '_resolve_final_output_directory'}
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.ns = dict(Path=Path, re=re, os=os, shutil=shutil, uuid=uuid,
                       time=SimpleNamespace(strftime=lambda fmt: '20261201_110245'))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<final_output>', 'exec'), self.ns)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ns['folder_paths'] = SimpleNamespace(get_output_directory=lambda: str(self.root / "output"))

    def test_full_batch_timestamp_and_collision_for_mp4_and_mkv(self):
        allocate = self.ns['_next_output_path']
        for extension in ('mp4', 'mkv'):
            first = allocate(self.root, 'MyVideo', extension)
            self.assertEqual(first.name, f'MyVideo_20261201_110245.{extension}')
            first.write_bytes(b'old')
            second = allocate(self.root, 'MyVideo', extension)
            self.assertEqual(second.name, f'MyVideo_20261201_110245_00001.{extension}')
            self.assertEqual(first.read_bytes(), b'old')

    def test_clip_by_clip_keeps_each_export_even_with_same_prefix_and_second(self):
        publish = self.ns['_replace_output_from_preview']
        preview = self.root / 'preview.mp4'
        preview.write_bytes(b'first clip')
        out = self.root / 'exports'
        legacy = out / 'MyVideo.mp4'
        out.mkdir()
        legacy.write_bytes(b'previous project')
        first = publish(preview, out, 'MyVideo')
        # Preview rotation replaces the file, rather than editing a hardlink.
        preview.unlink()
        preview.write_bytes(b'first and second clip')
        second = publish(preview, out, 'MyVideo')
        self.assertEqual(first.name, 'MyVideo_20261201_110245.mp4')
        self.assertEqual(second.name, 'MyVideo_20261201_110245_00001.mp4')
        self.assertEqual(first.read_bytes(), b'first clip')
        self.assertEqual(second.read_bytes(), b'first and second clip')
        self.assertEqual(legacy.read_bytes(), b'previous project')

    def test_face_enabled_output_is_independent_of_neutral_preview(self):
        preview=self.root/'preview.mp4'; preview.write_bytes(b'neutral')
        out=self.ns['_replace_output_from_preview'](preview,self.root/'exports','MyVideo',copy_only=True)
        self.assertNotEqual(out.stat().st_ino,preview.stat().st_ino)
        out.write_bytes(b'corrected')
        self.assertEqual(preview.read_bytes(),b'neutral')

    def test_empty_output_directory_uses_comfy_root(self):
        resolve = self.ns['_resolve_final_output_directory']
        self.assertEqual(resolve(''), self.root / 'output')
        self.assertTrue((self.root / 'output').is_dir())

    def test_relative_output_directory_is_nested_under_comfy_root(self):
        resolve = self.ns['_resolve_final_output_directory']
        out = resolve('extender/subfolder')
        self.assertEqual(out, self.root / 'output' / 'extender' / 'subfolder')
        self.assertTrue(out.is_dir())
        self.assertFalse((self.root / 'extender').exists())
        preview = self.root / 'preview.mp4'
        preview.write_bytes(b'video')
        destination = self.ns['_replace_output_from_preview'](preview, out, 'MyVideo')
        self.assertEqual(destination, out / 'MyVideo_20261201_110245.mp4')

    def test_absolute_inside_output_and_reject_paths_outside(self):
        resolve = self.ns['_resolve_final_output_directory']
        inside = self.root / 'output' / 'absolute'
        self.assertEqual(resolve(str(inside)), inside)
        for outside in ('../escape', str(self.root / 'external')):
            with self.subTest(outside=outside), self.assertRaises(ValueError):
                resolve(outside)
        self.assertFalse((self.root / 'escape').exists())
        self.assertFalse((self.root / 'external').exists())

    def test_ref2va_and_fl2va_use_shared_output_helpers(self):
        for filename, function in [('motion_context_disk.py', 'export'), ('fl2va_engine.py', 'export_fl2va_final')]:
            tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
            fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == function)
            calls = {getattr(node.func, 'id', getattr(node.func, 'attr', None)) for node in ast.walk(fn) if isinstance(node, ast.Call)}
            self.assertIn('_resolve_final_output_directory', calls)
            self.assertIn('_next_output_path', calls)
            self.assertIn('_replace_output_from_preview', calls)


if __name__ == '__main__':
    unittest.main()
