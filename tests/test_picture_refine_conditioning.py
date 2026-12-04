"""Static-isolated tests: conditioning logic without importing the GPU/ComfyUI stack."""
import ast
import re
from pathlib import Path
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]

def extract(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf8'))
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(defs) == len(names), f"Missing {set(names)-{node.name for node in defs}}"
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace

class FakeEncoder:
    def tokenize(self, text, **kw):
        return {'text': text, 'refs': kw.get('minimax_ref_items', None)}
    def encode_from_tokens_scheduled(self, tokens):
        return [{'encoded': tokens}]

class PictureConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = extract(ROOT/'extender.py', {'_remap_numbered_tags', '_refine_picture_inputs'}, {
            're': re, '_PICTURE_TAG_RE': re.compile(r'<Picture\s+(\d+)>', re.I),
            '_VIDEO_TAG_RE': re.compile(r'<Video\s+(\d+)>', re.I),
            '_AUDIO_TAG_RE': re.compile(r'<Audio\s+(\d+)>', re.I),
            'MAX_IMAGE_REFS': 9, 'MAX_VIDEO_REFS': 3, 'MAX_STANDALONE_AUDIO_REFS':3,
        })
        cls.conditioning = staticmethod(extract(ROOT/'open_h3_regenerate_engine.py', {'_text_conditioning'}, cls.ns | {
            'node_helpers': types.SimpleNamespace(conditioning_set_values=lambda cond, values: [dict(x, **values) for x in cond])
        })['_text_conditioning'])

    def test_single_local_slot_renumbered_only_picture(self):
        items = [{'type':'image','data':'ref4'}, {'type':'video','data':'video'}]
        blocks = [{'kind':'image','latent':'ref4_latent'}, {'kind':'video','latent':'video_latent'}]
        pic_prompt, pics, latents = self.ns['_refine_picture_inputs'](
            'Portrait <Picture 4> with <Video 2> and <Audio 1>', items, blocks, [4]
        )
        self.assertIn('<Picture 1>',pic_prompt)
        result = self.conditioning(FakeEncoder(), 'Portrait <Picture 4> with <Video 2> and <Audio 1>',
                                   picture_prompt=pic_prompt, picture_items=pics, picture_blocks=latents)
        self.assertEqual(result[0]['encoded']['text'], 'Portrait <Picture 1> with  and')
        self.assertEqual(result[0]['encoded']['refs'], [{'type':'image','data':'ref4'}])
        self.assertEqual(result[0]['minimax_refs'], [{'kind':'image','latent':'ref4_latent'}])

    def test_off_uses_original_nvidia_text_only(self):
        result = self.conditioning(FakeEncoder(), 'Portrait <Picture 4> <Audio 1>')
        self.assertEqual(result, [{'encoded': {'text': 'Portrait', 'refs': None}}])

    def test_no_pictures_falls_back(self):
        self.assertEqual(self.ns['_refine_picture_inputs']('A cat', [], [], []), (None, None, None))

    def test_reject_misaligned_refs(self):
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.ns['_refine_picture_inputs']('A cat <Picture 1>', [{'type':'image'}], [], [1])

if __name__ == '__main__': unittest.main()
