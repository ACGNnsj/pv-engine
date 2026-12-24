from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from pv_builder import key, layer, render_text_png

FONT = os.environ.get(
    "PV_TEST_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
)


class PvBuilderTests(unittest.TestCase):
    def test_layer_includes_clip(self) -> None:
        item = layer(
            "left_char",
            texture="shiki.png",
            pos=[-0.45, 0.0],
            clip=[0.0, 0.0, 0.495, 1.0],
        )

        self.assertEqual(item["clip"], [0.0, 0.0, 0.495, 1.0])
        self.assertEqual(item["texture"], "shiki.png")

    def test_key_omits_unset_fields(self) -> None:
        self.assertEqual(key(0.8, 1.0), {"t": 0.8, "v": 1.0})
        self.assertEqual(
            key(0.0, [0.0, 0.15, 1.0, 0.0], "ease_out"),
            {"t": 0.0, "v": [0.0, 0.15, 1.0, 0.0], "ease": "ease_out"},
        )

    def test_render_text_png_is_cached_and_supports_vertical_columns(self) -> None:
        if not Path(FONT).exists():
            self.skipTest("DejaVuSans font not available; set PV_TEST_FONT")
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            vertical = render_text_png(
                "AB\nCD",
                assets,
                FONT,
                font_size=24,
                vertical=True,
                line_spacing=4,
                pad=3,
            )
            vertical_path = assets / vertical
            first_mtime = vertical_path.stat().st_mtime_ns

            self.assertEqual(
                render_text_png(
                    "AB\nCD",
                    assets,
                    FONT,
                    font_size=24,
                    vertical=True,
                    line_spacing=4,
                    pad=3,
                ),
                vertical,
            )
            self.assertEqual(vertical_path.stat().st_mtime_ns, first_mtime)

            horizontal = render_text_png(
                "JP\nCN", assets, FONT, font_size=24, line_spacing=4, pad=3
            )
            with Image.open(vertical_path) as v_img, Image.open(assets / horizontal) as h_img:
                self.assertEqual(v_img.mode, "RGBA")
                self.assertEqual(h_img.mode, "RGBA")
                self.assertGreater(v_img.height, v_img.width)
                self.assertGreater(h_img.height, h_img.width // 2)
                self.assertGreater(v_img.getchannel("A").getextrema()[1], 0)
    def test_font_content_change_invalidates_cache(self) -> None:
        if not Path(FONT).exists():
            self.skipTest("DejaVuSans font not available; set PV_TEST_FONT")
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            font_copy = assets / "font.ttf"
            font_copy.write_bytes(Path(FONT).read_bytes())
            first = render_text_png("A", assets, str(font_copy), font_size=24, pad=3)
            font_data = bytearray(font_copy.read_bytes())
            font_data[-1] ^= 1
            font_copy.write_bytes(font_data)
            changed = render_text_png("A", assets, str(font_copy), font_size=24, pad=3)

            self.assertNotEqual(first, changed)

    def test_vertical_descender_is_not_cropped(self) -> None:
        if not Path(FONT).exists():
            self.skipTest("DejaVuSans font not available; set PV_TEST_FONT")
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            rendered = render_text_png(
                "g", assets, FONT, font_size=48, vertical=True, pad=2
            )
            font = ImageFont.truetype(FONT, 48)
            dummy = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
            box = dummy.textbbox((0, 0), "g", font=font)
            with Image.open(assets / rendered) as img:
                self.assertGreaterEqual(img.height, box[3] - box[1] + 4)

    def test_failed_save_leaves_no_cache_file(self) -> None:
        if not Path(FONT).exists():
            self.skipTest("DejaVuSans font not available; set PV_TEST_FONT")
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            with patch.object(Image.Image, "save", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    render_text_png("A", assets, FONT, font_size=24, pad=3)

            cache_dir = assets / "_text"
            self.assertEqual(list(cache_dir.glob("*.png")), [])
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
