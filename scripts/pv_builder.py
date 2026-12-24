"""Tiny helpers for building pv-engine scenes.

Install the text-rendering dependency once with ``pip install pillow``.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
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

    font_digest = hashlib.sha256(Path(font_path).read_bytes()).hexdigest()
    sig = hashlib.sha256(
        f"{text}|{font_path}|{font_digest}|{font_size}|{color}|{vertical}|{line_spacing}|{pad}".encode()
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
        row_height = font_size + 4
        glyph_boxes: list[tuple[int, int, int, int, int, int]] = []
        col_bounds: list[tuple[float, float]] = []
        for col_index, col in enumerate(cols):
            bounds: list[tuple[float, float, float, float]] = []
            for row, ch in enumerate(col):
                box = dummy.textbbox((0, row * row_height), ch, font=font)
                bounds.append(box)
                glyph_boxes.append((col_index, row, box[0], box[1], box[2], box[3]))
            if bounds:
                col_bounds.append(
                    (min(box[0] for box in bounds), max(box[2] for box in bounds))
                )
            else:
                col_bounds.append((0.0, float(font_size)))

        ink_top = min((box[3] for box in glyph_boxes), default=0.0)
        ink_bottom = max((box[5] for box in glyph_boxes), default=0.0)
        content_width = sum(right - left for left, right in col_bounds) + line_spacing * max(
            len(cols) - 1, 0
        )
        width = int(content_width + pad * 2 + 0.999)
        height = int(ink_bottom - ink_top + pad * 2 + 0.999)
        img = Image.new("RGBA", (max(width, 2), max(height, 2)), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        column_origins: list[float] = []
        cursor = float(width - pad)
        for left, right in col_bounds:
            cursor -= right - left
            column_origins.append(cursor - left)
            cursor -= line_spacing

        for col_index, row, left, top, _right, _bottom in glyph_boxes:
            ch = cols[col_index][row]
            origin_x = column_origins[col_index]
            origin_y = pad - ink_top
            draw.text((origin_x, origin_y + row * row_height), ch, font=font, fill=color)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out.parent, prefix=f".{out.stem}.", suffix=".tmp", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        img.save(tmp_path, format="PNG")
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return rel
