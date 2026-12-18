#!/usr/bin/env python3
"""The tracker daemon's parts that need no model: python3 tests/test_tracker.py

(Understanding a spoken request is tested in rs/src/track.rs: cargo test.)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tracker as t  # noqa: E402


class Geometry(unittest.TestCase):
    screen = (0.0, 0.0, 2560.0, 1440.0)

    def test_window(self):
        self.assertEqual(t.search_window([], self.screen), self.screen)
        self.assertEqual(t.search_window([(1000, 500, 100, 100)], self.screen), (810.0, 310.0, 480.0, 480.0))
        # At a corner it stays on screen and keeps its size.
        self.assertEqual(t.search_window([(2500, 1400, 50, 30)], self.screen), (2080.0, 960.0, 480.0, 480.0))
        # Something huge: never larger than the screen.
        self.assertEqual(t.search_window([(0, 0, 2560, 1440)], self.screen), self.screen)

    def test_smooth(self):
        old = [("pen", (100.0, 100.0, 50.0, 50.0))]
        (label, box), = t.smooth(old, [("pen", (110.0, 100.0, 50.0, 50.0))], keep=0.5)
        self.assertEqual((label, box), ("pen", (105.0, 100.0, 50.0, 50.0)))
        # A jump, or another thing's box, is taken as it is.
        far = [("pen", (900.0, 100.0, 50.0, 50.0))]
        self.assertEqual(t.smooth(old, far), far)
        other = [("cup", (100.0, 100.0, 50.0, 50.0))]
        self.assertEqual(t.smooth(old, other), other)

    def test_ppm(self):
        w, h, rgb = t.parse_ppm(b"P6\n# made by a test\n2 1\n255\n" + bytes(range(6)))
        self.assertEqual((w, h, bytes(rgb)), (2, 1, bytes(range(6))))
        with self.assertRaises(ValueError):
            t.parse_ppm(b"P6\n2 2\n255\n\x00")

    def test_message(self):
        self.assertEqual(
            t.overlay_message([("pen", (1.04, 2.0, 3.0, 4.0))]),
            '{"shape": "tracks", "boxes": [{"x": 1.0, "y": 2.0, "w": 3.0, "h": 4.0, "label": "pen"}]}\n',
        )


class ModelParsing(unittest.TestCase):
    def test_parse_boxes_pixels_and_norm1000(self):
        raw = '[{"name": "pen", "x": 100, "y": 200, "w": 50, "h": 250}]'
        self.assertEqual(t.parse_boxes(raw, ["pen"], 1920, 1080, norm1000=False), [("pen", (100.0, 200.0, 50.0, 250.0))])
        self.assertEqual(t.parse_boxes(raw, ["pen"], 1920, 1080, norm1000=True), [("pen", (192.0, 216.0, 96.0, 270.0))])

    def test_model_endpoint_gemini_and_openai_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.toml"
            cfg.write_text('provider = "gemini:gemini-3.1-flash-lite"\n[keys]\ngemini = "TEST_GEM_KEY"\n', encoding="utf-8")
            old = os.environ.get("TEST_GEM_KEY")
            os.environ["TEST_GEM_KEY"] = "secret-test"
            try:
                ep = t.model_endpoint(cfg)
                self.assertIsNotNone(ep)
                kind, url, model, key = ep
                self.assertEqual(kind, "gemini")
                self.assertTrue(url.endswith("/models/gemini-3.1-flash-lite:generateContent"))
                self.assertEqual(model, "gemini-3.1-flash-lite")
                self.assertEqual(key, "secret-test")
            finally:
                if old is None:
                    os.environ.pop("TEST_GEM_KEY", None)
                else:
                    os.environ["TEST_GEM_KEY"] = old

    def test_load_settings_respects_bool_and_float(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "listener.toml"
            cfg.write_text("tracker_ask_model = false\ntracker_recheck_s = 12\n", encoding="utf-8")
            settings = t.load_settings(cfg)
            self.assertFalse(settings.ask_model)
            self.assertEqual(settings.recheck_s, 12.0)


if __name__ == "__main__":
    unittest.main()
