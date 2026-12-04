"""Regression coverage: clip-local audio refs must not be cut to clip duration."""
import ast
from collections.abc import Mapping
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]


def _function(name):
    tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


class DummyAudioVAE:
    audio_sample_rate = 32000

    def encode(self, waveform):
        # Shape only matters to the helper; keep one latent frame per 1000 samples.
        t = max(1, int(waveform.shape[1]) // 1000)
        return torch.zeros((1, 32, 2, t))


class LocalAudioFullReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = {
            "Mapping": Mapping,
            "torch": torch,
            "MAX_STANDALONE_AUDIO_REFS": 3,
            "MAX_REF_AUDIO_SECONDS": 15.0,
            "MIN_REF_AUDIO_SECONDS": 1.0,
            "REF_AUDIO_TIMELINE_SPLIT_SECONDS": 5.0,
            "torchaudio": type("TA", (), {"functional": type("F", (), {"resample": staticmethod(lambda w, _a, _b: w)})}),
        }
        for name in ("_audio_duration_seconds", "_slice_ref_audio", "_encode_ref_audio", "_prepare_standalone_audio_refs"):
            node = _function(name)
            exec(compile(ast.Module(body=[node], type_ignores=[]), "audio_helpers", "exec"), ns)
        cls.prepare = staticmethod(ns["_prepare_standalone_audio_refs"])

    @staticmethod
    def _audio(seconds, sr=32000):
        return {"waveform": torch.zeros((1, 1, int(seconds * sr))), "sample_rate": sr}

    def test_local_audio_keeps_full_source_when_longer_than_clip(self):
        audio = self._audio(12.0)
        _items, blocks, slots = self.prepare(
            DummyAudioVAE(), [audio], {1: 0.0}, 5.0,
            cache={}, full_audio_slots={1},
        )
        self.assertEqual(slots, [1])
        # 12s * 32000 samples -> latent length reflects the full source, not 5s.
        self.assertEqual(blocks[0]["audio_latent"].shape[-1], 384)

    def test_global_audio_behavior_is_unchanged(self):
        audio = self._audio(12.0)
        _items, blocks, slots = self.prepare(
            DummyAudioVAE(), [audio], {1: 0.0}, 5.0,
            cache={}, full_audio_slots=set(),
        )
        self.assertEqual(slots, [1])
        self.assertEqual(blocks[0]["audio_latent"].shape[-1], 160)

    def test_local_audio_still_obeys_h3_15s_limit(self):
        audio = self._audio(20.0)
        _items, blocks, slots = self.prepare(
            DummyAudioVAE(), [audio], {1: 0.0}, 5.0,
            cache={}, full_audio_slots={1},
        )
        self.assertEqual(slots, [1])
        self.assertEqual(blocks[0]["audio_latent"].shape[-1], 480)


if __name__ == "__main__":
    unittest.main()
