"""Tiny helpers for building pv-engine scenes.

Install the text-rendering dependency once with ``pip install pillow``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def key(
    t: float,
    v: Any,
    ease: str | None = None,
    ctrl: list[float] | None = None,
) -> dict[str, Any]:
    """Return one animation key in the scene JSON format."""

    item: dict[str, Any] = {"t": t, "v": v}
    if ease is not None:
        item["ease"] = ease
    if ctrl is not None:
        item["ctrl"] = ctrl
    return item


def layer(
    layer_id: str,
    texture: Any = None,
    shader: Any = None,
    pos: Any = None,
    scale: Any = None,
    rotation: Any = None,
    opacity: Any = None,
    parallax: float = 0.0,
    blend: str = "normal",
    params: Any = None,
    clip: Any = None,
    sequence: Any = None,
) -> dict[str, Any]:
    """Build one layer dictionary, omitting unset optional fields."""

    values = (
        ("texture", texture),
        ("shader", shader),
        ("pos", pos),
        ("scale", scale),
        ("rotation", rotation),
        ("opacity", opacity),
        ("params", params),
        ("clip", clip),
        ("sequence", sequence),
    )
    result: dict[str, Any] = {"id": layer_id}
    result.update((name, value) for name, value in values if value is not None)
    if parallax:
        result["parallax"] = parallax
    if blend != "normal":
        result["blend"] = blend
    return result


def render_text_png(
    text: str,
    assets_dir: str | Path,
    font_path: str,
    font_size: int = 120,
    color: tuple[int, int, int, int] = (240, 240, 240, 255),
    vertical: bool = False,
    line_spacing: int = 12,
    pad: int = 32,
) -> str:
    """Render text to a transparent PNG under ``assets_dir/_text``.

    The filename is content-addressed, so unchanged text and typography reuse
    the cached image. The returned path is relative to ``assets_dir``.
    """

    sig = hashlib.sha1(
        f"{text}|{font_path}|{font_size}|{color}|{vertical}|{line_spacing}|{pad}".encode()
    ).hexdigest()[:12]
    rel = f"_text/{sig}.png"
    out = Path(assets_dir) / rel
    if out.exists():
        return rel

    out.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(font_path, font_size)
    dummy = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

    if not vertical:
        box = dummy.multiline_textbbox(
            (0, 0), text, font=font, spacing=line_spacing, align="center"
        )
        width = int(box[2] - box[0] + pad * 2 + 0.999)
        height = int(box[3] - box[1] + pad * 2 + 0.999)
        img = Image.new("RGBA", (max(width, 2), max(height, 2)), (0, 0, 0, 0))
        ImageDraw.Draw(img).multiline_text(
            (pad - box[0], pad - box[1]),
            text,
            font=font,
            fill=color,
            spacing=line_spacing,
            align="center",
        )
    else:
        # Split on newlines into columns, laid out from right to left.
        cols = text.splitlines() or [""]
        col_widths = []
        for col in cols:
            widths = [dummy.textlength(ch, font=font) for ch in col]
            col_widths.append(max(widths) if widths else font_size)
        advances = []
        for index, col_width in enumerate(col_widths):
            advance = col_width + (line_spacing if index < len(col_widths) - 1 else 0)
            advances.append(advance)
        width = int(sum(advances) + pad * 2 + 0.999)
        row_height = font_size + 4
        max_chars = max((len(col) for col in cols), default=1)
        height = max_chars * row_height + pad * 2
        img = Image.new("RGBA", (max(width, 2), max(height, 2)), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        x = width - pad
        for col, advance in zip(cols, advances):
            for row, ch in enumerate(col):
                char_width = dummy.textlength(ch, font=font)
                draw.text((x - char_width, pad + row * row_height), ch, font=font, fill=color)
            x -= advance

    img.save(out)
    return rel
