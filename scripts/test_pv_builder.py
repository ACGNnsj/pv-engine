from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pv_builder import key, layer, render_text_png

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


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


if __name__ == "__main__":
    unittest.main()
