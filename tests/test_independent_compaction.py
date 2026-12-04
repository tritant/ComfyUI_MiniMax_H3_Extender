"""Independent Ref2VA compaction and stale-offset cleanup, CPU only.

The production functions are loaded from source (no torch/ComfyUI import):
compact_cache() from ref2va_independent.py, the manifest loader from
motion_context_disk.py and the byte-copy helpers from fl2va_engine.py.
"""
import ast
import json
import logging
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
import time
import types
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
PKG = "h3_compaction_test"

MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 12   # a real MP4 starts with ftyp


def load_module(name, filename, functions=(), assignments=()):
    """Execute only the selected top-level functions/assignments of a file."""
    module = types.ModuleType(f"{PKG}.{name}")
    module.__dict__.update({
        "__package__": PKG, "json": json, "logging": logging, "os": os, "Path": Path,
        "re": re, "shutil": shutil, "time": time, "uuid": uuid,
        "_LOG": logging.getLogger("h3_compaction_test"),
    })
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in assignments for t in node.targets
        ):
            keep.append(node)
    exec(compile(ast.Module(body=keep, type_ignores=[]), filename, "exec"), module.__dict__)
    sys.modules[module.__name__] = module
    return module


class IndependentCompaction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.modules[PKG] = types.ModuleType(PKG)
        sys.modules[PKG].__path__ = []
        cls.d = load_module("motion_context_disk", "motion_context_disk.py", functions={
            "_load_manifest_from_paths", "_recover_manifest", "_ensure_data_file", "_segment_start",
            "_segment_end", "_write_json_atomic", "_final_frame_count", "_decoded_audio_cache_path",
            "_embedded_decoded_pcm", "_drop_stale_independent_derivatives", "_safe_name", "_byte_range",
        }, assignments={
            "CACHE_VERSION", "_DATA_MAGIC", "_DATA_START", "_AUDIO_CACHE_MAGIC",
            "_AUDIO_CACHE_START", "_STALE_INDEPENDENT_WARNED",
        })
        cls.f = load_module("fl2va_engine", "fl2va_engine.py", functions={
            "_copy_cache_spec", "_should_compact",
        }, assignments={
            "_COMPACT_LATENT_DEAD_BYTES", "_COMPACT_LATENT_RATIO_MIN_DEAD", "_COMPACT_AUDIO_DEAD_BYTES",
            "_COMPACT_AUDIO_RATIO_MIN_DEAD", "_COMPACT_RATIO", "_COMPACT_COPY_CHUNK",
        })
        cls.ind = load_module("ref2va_independent", "ref2va_independent.py",
                              functions={"cache_owner_id", "compact_cache"})

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.d._chain_paths = lambda owner: (self.root / f"{owner}.h3cache", self.root / f"{owner}.json")
        self.data, self.meta = self.d._chain_paths(self.ind.cache_owner_id("9"))
        self.audio = self.d._decoded_audio_cache_path(self.data)

    # -- synthetic cache: three clips inherited from Motion ON ---------------
    def write_cache(self, *, embedded_pcm=False, audio_cache=False, dead=4096):
        segments, audio_bytes = [], bytearray(self.d._AUDIO_CACHE_MAGIC)
        with open(self.data, "wb") as fh:
            fh.write(self.d._DATA_MAGIC)
            fh.write(b"D" * dead)                           # an older retake
            for i in range(3):
                video = {"offset": fh.tell(), "nbytes": 300, "dtype": "uint8", "shape": [300]}
                fh.write(bytes([65 + i]) * 300)
                audio = {"offset": fh.tell(), "nbytes": 120, "dtype": "uint8", "shape": [120]}
                fh.write(bytes([97 + i]) * 120)
                desc = {"clip_id": f"c{i}", "index": i, "frames": 22, "trim_frames": 0,
                        "video": video, "audio": audio, "latent_end": fh.tell(), "validated": True}
                desc["decoded_mp4_blob"] = {"offset": fh.tell(), "nbytes": len(MP4) + 100}
                fh.write(MP4 + bytes([48 + i]) * 100)
                if embedded_pcm:
                    wave = {"offset": fh.tell(), "nbytes": 64, "dtype": "uint8", "shape": [64]}
                    fh.write(f"PCM-c{i}".encode().ljust(64, b"~"))
                    desc["decoded_audio"] = {"waveform": wave, "sample_rate": 32000}
                elif audio_cache:
                    wave = {"offset": len(audio_bytes), "nbytes": 64, "dtype": "uint8", "shape": [64]}
                    audio_bytes += f"AUD-c{i}".encode().ljust(64, b"~")
                    desc["decoded_audio"] = {"storage": "audio_cache", "waveform": wave, "sample_rate": 32000}
                desc["segment_end"] = fh.tell()
                segments.append(desc)
        if audio_cache or embedded_pcm:
            self.audio.write_bytes(bytes(audio_bytes))
        self.original_latents = {s["clip_id"]: self.read(self.data, s["video"]) + self.read(self.data, s["audio"])
                                 for s in segments}
        manifest = {"version": self.d.CACHE_VERSION, "sequence_mode": "ref2va_independent",
                    "fps": 24.0, "geometry": None, "segments": segments, "final_frame_count": 66}
        self.meta.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    @staticmethod
    def read(path, spec):
        with open(path, "rb") as fh:
            fh.seek(spec["offset"])
            return fh.read(spec["nbytes"])

    def saved(self):
        return json.loads(self.meta.read_text(encoding="utf-8"))

    # -- compaction -----------------------------------------------------------
    def test_compaction_drops_inherited_blobs_and_keeps_latents(self):
        self.write_cache()
        updated, info = self.ind.compact_cache("9", force=True)
        self.assertTrue(info["compacted"])
        self.assertEqual(updated, self.saved())
        end = len(self.d._DATA_MAGIC)
        for desc in updated["segments"]:
            self.assertNotIn("decoded_mp4_blob", desc)
            self.assertNotIn("latent_end", desc)
            latents = self.read(self.data, desc["video"]) + self.read(self.data, desc["audio"])
            self.assertEqual(latents, self.original_latents[desc["clip_id"]])
            end += 420
            self.assertEqual(desc["segment_end"], end)
        self.assertEqual(self.data.stat().st_size, end)
        # Idempotent: nothing left to reclaim, nothing changes.
        again, info = self.ind.compact_cache("9", force=True)
        self.assertFalse(info["compacted"])
        self.assertEqual(again["segments"], updated["segments"])

    def test_embedded_pcm_moves_into_the_audio_cache(self):
        self.write_cache(embedded_pcm=True)
        self.audio.unlink()                          # no audio cache yet
        updated, _ = self.ind.compact_cache("9", force=True)
        self.assertTrue(self.audio.read_bytes().startswith(self.d._AUDIO_CACHE_MAGIC))
        for desc in updated["segments"]:
            meta = desc["decoded_audio"]
            self.assertEqual(meta["storage"], "audio_cache")
            self.assertEqual(self.read(self.audio, meta["waveform"])[:6], f"PCM-{desc['clip_id']}".encode())

    def test_embedded_pcm_appends_to_an_existing_audio_cache_verbatim(self):
        manifest = self.write_cache(audio_cache=True)
        segments = manifest["segments"]
        # Clip c1 comes from an older chain whose PCM is embedded in the latent
        # file. The audio cache holds only c0/c2, with no dead bytes to reclaim.
        audio = bytearray(self.d._AUDIO_CACHE_MAGIC)
        for i in (0, 2):
            wave = segments[i]["decoded_audio"]["waveform"]
            data = self.read(self.audio, wave)
            segments[i]["decoded_audio"]["waveform"] = dict(wave, offset=len(audio))
            audio += data
        self.audio.write_bytes(bytes(audio))
        before = self.audio.read_bytes()
        with open(self.data, "ab") as fh:
            wave = {"offset": fh.tell(), "nbytes": 64, "dtype": "uint8", "shape": [64]}
            fh.write(b"PCM-c1".ljust(64, b"~"))
        segments[1]["decoded_audio"] = {"waveform": wave, "sample_rate": 32000}
        segments[1]["segment_end"] = wave["offset"] + 64
        segments[2]["segment_end"] = wave["offset"] + 64
        self.meta.write_text(json.dumps(manifest), encoding="utf-8")

        updated, _ = self.ind.compact_cache("9", force=True)

        self.assertTrue(self.audio.read_bytes().startswith(before))
        got = {d["clip_id"]: self.read(self.audio, d["decoded_audio"]["waveform"])[:6] for d in updated["segments"]}
        self.assertEqual(got, {"c0": b"AUD-c0", "c1": b"PCM-c1", "c2": b"AUD-c2"})

    def test_unreadable_embedded_pcm_is_dropped_not_fatal(self):
        manifest = self.write_cache(embedded_pcm=True)
        manifest["segments"][2]["decoded_audio"]["waveform"]["nbytes"] = 0
        self.meta.write_text(json.dumps(manifest), encoding="utf-8")
        updated, info = self.ind.compact_cache("9", force=True)
        self.assertTrue(info["compacted"])
        self.assertNotIn("decoded_audio", updated["segments"][2])
        self.assertEqual(updated["segments"][0]["decoded_audio"]["storage"], "audio_cache")

    # -- caches already compacted by v3.1.1 --------------------------------
    def compact_like_311(self, manifest):
        """Repack latents only and keep blob/PCM offsets, as v3.1.1 did."""
        out = bytearray(self.d._DATA_MAGIC)
        segments = []
        for desc in manifest["segments"]:
            item = dict(desc)
            for key in ("video", "audio"):
                spec = dict(item[key])
                data = self.read(self.data, spec)
                spec["offset"] = len(out)
                out += data
                item[key] = spec
            item["segment_end"] = len(out)
            segments.append(item)
        self.data.write_bytes(bytes(out))
        manifest = dict(manifest, segments=segments)
        self.meta.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_loader_ignores_stale_offsets_from_older_compaction(self):
        self.compact_like_311(self.write_cache(embedded_pcm=True))
        on_disk = self.meta.read_text(encoding="utf-8")

        manifest = self.d._load_manifest_from_paths(self.data, self.meta)

        for desc in manifest["segments"]:
            self.assertNotIn("decoded_mp4_blob", desc)
            self.assertNotIn("latent_end", desc)
            self.assertNotIn("decoded_audio", desc)
        self.assertEqual(self.meta.read_text(encoding="utf-8"), on_disk, "loading never writes")
        # Save Project's forced compaction has nothing left to reclaim here, but
        # it still hands the cleaned descriptors to the archive.
        result, info = self.ind.compact_cache("9", force=True)
        self.assertFalse(info["compacted"])
        self.assertTrue(all("decoded_mp4_blob" not in d for d in result["segments"]))

    def test_loader_drops_in_file_stale_pcm_without_any_blob(self):
        # A 3.1.1-compacted cache with embedded PCM metadata but no MP4 blob:
        # the old PCM offsets now land on latent bytes inside the file.
        manifest = self.write_cache(embedded_pcm=True, dead=0)
        for desc in manifest["segments"]:
            desc.pop("decoded_mp4_blob")
            desc.pop("latent_end")
        compacted = self.compact_like_311(manifest)
        size = self.data.stat().st_size
        inside = [d for d in compacted["segments"]
                  if d["decoded_audio"]["waveform"]["offset"] + 64 <= size]
        self.assertGreaterEqual(len(inside), 2, "scenario: stale PCM offsets inside the file")
        for desc in inside:
            self.assertFalse(self.read(self.data, desc["decoded_audio"]["waveform"]).startswith(b"PCM-"))

        loaded = self.d._load_manifest_from_paths(self.data, self.meta)

        self.assertTrue(all("decoded_audio" not in d for d in loaded["segments"]))

    def test_one_invalid_blob_leaves_the_other_entries_alone(self):
        manifest = self.write_cache(embedded_pcm=True)
        manifest["segments"][2]["decoded_mp4_blob"]["offset"] += 1     # no longer an MP4 start
        self.meta.write_text(json.dumps(manifest), encoding="utf-8")

        loaded = self.d._load_manifest_from_paths(self.data, self.meta)

        segments = loaded["segments"]
        self.assertNotIn("decoded_mp4_blob", segments[2])
        self.assertNotIn("latent_end", segments[2])
        self.assertIn("decoded_mp4_blob", segments[0])
        self.assertIn("decoded_mp4_blob", segments[1])
        for desc in segments:
            wave = desc["decoded_audio"]["waveform"]
            self.assertEqual(self.read(self.data, wave)[:6], f"PCM-{desc['clip_id']}".encode())

    def test_stale_blob_on_latent_bytes_is_dropped_even_if_they_look_like_mp4(self):
        manifest = self.write_cache()
        compacted = self.compact_like_311(manifest)
        # Make latent bytes look like an MP4 header right where a stale blob points.
        target = compacted["segments"][1]["video"]["offset"]
        compacted["segments"][0]["decoded_mp4_blob"] = {"offset": target, "nbytes": 64}
        raw = bytearray(self.data.read_bytes())
        raw[target + 4:target + 8] = b"ftyp"
        self.data.write_bytes(bytes(raw))
        self.meta.write_text(json.dumps(compacted), encoding="utf-8")

        loaded = self.d._load_manifest_from_paths(self.data, self.meta)

        self.assertNotIn("decoded_mp4_blob", loaded["segments"][0])

    def test_loader_keeps_valid_inherited_blobs_and_other_modes(self):
        manifest = self.write_cache(embedded_pcm=True)
        loaded = self.d._load_manifest_from_paths(self.data, self.meta)
        self.assertEqual(loaded["segments"], manifest["segments"])
        # Motion ON caches own their blobs; the independent cleanup never runs there.
        self.compact_like_311(dict(manifest, sequence_mode="ref2va"))
        causal = self.d._load_manifest_from_paths(self.data, self.meta)
        self.assertTrue(all("decoded_mp4_blob" in d for d in causal["segments"]))


if __name__ == "__main__":
    unittest.main()
