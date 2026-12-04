"""CPU-only regression coverage for dict-like ComfyUI AUDIO payloads (#87)."""
import ast
from collections.abc import Mapping
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]


def _functions(*names):
    tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
    wanted = set(names)
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]


class LazyAudioLike(Mapping):
    """Minimal Mapping payload representative of lazy AUDIO wrappers."""
    def __init__(self, waveform, sample_rate):
        self._data = {"waveform": waveform, "sample_rate": sample_rate}

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class AudioMappingCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = {"Mapping": Mapping, "torch": torch}
        nodes = _functions("_audio_duration_seconds", "_slice_ref_audio")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "audio_helpers", "exec"), ns)
        cls.duration = staticmethod(ns["_audio_duration_seconds"])
        cls.slice_audio = staticmethod(ns["_slice_ref_audio"])

    def test_regular_dict_still_works(self):
        audio = {"waveform": torch.zeros((1, 2, 48000)), "sample_rate": 48000}
        self.assertEqual(self.duration(audio), 1.0)
        sliced = self.slice_audio(audio, 0.25, 0.5, "dict", False)
        self.assertEqual(sliced["waveform"].shape[-1], 24000)
        self.assertEqual(sliced["sample_rate"], 48000)

    def test_mapping_audio_payload_is_accepted(self):
        audio = LazyAudioLike(torch.zeros((1, 2, 48000)), 48000)
        self.assertEqual(self.duration(audio), 1.0)
        sliced = self.slice_audio(audio, 0.25, 0.5, "lazy", False)
        self.assertEqual(sliced["waveform"].shape[-1], 24000)
        self.assertEqual(sliced["sample_rate"], 48000)

    def test_non_mapping_payload_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid AUDIO reference payload"):
            self.duration(object())


if __name__ == "__main__":
    unittest.main()
