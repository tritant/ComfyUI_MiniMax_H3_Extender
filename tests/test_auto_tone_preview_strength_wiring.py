"""Ensure every preview-only Auto Tone path honours the selected strength."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AutoTonePreviewStrengthWiring(unittest.TestCase):
    def test_preview_analysis_forwards_strength(self):
        source = (ROOT / 'motion_context_disk.py').read_text()
        self.assertIn('def _auto_tone_timeline(ffmpeg, assembled_video_path, manual_timeline, strength=100.0):', source)
        self.assertIn('analyze_assembled_video(ffmpeg, assembled_video_path, manual_timeline, strength=strength)', source)
        self.assertIn('float(body.get("auto_tone_strength", 100.0))', source)
        self.assertIn('float(request.query.get("auto_tone_strength", 100.0))', source)

    def test_frontend_includes_strength_in_both_preview_requests(self):
        source = (ROOT / 'web/live_preview.js').read_text()
        self.assertIn('params.set("auto_tone_strength", String(normalizeAutoToneStrength(node)));', source)
        self.assertIn('auto_tone_strength: normalizeAutoToneStrength(node),', source)


if __name__ == '__main__':
    unittest.main()
