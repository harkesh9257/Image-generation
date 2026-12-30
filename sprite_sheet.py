from typing import List, Tuple

import numpy as np
from PIL import Image


def trim_near_white(img: Image.Image, threshold: int = 242) -> Image.Image:
    """Trim excess near-white outer margin so each sticker centers cleanly in its cell."""
    rgb = img.convert("RGB")
    arr = np.array(rgb)
    # Any pixel where at least one channel is below threshold counts as foreground
    mask = np.any(arr < threshold, axis=2)
    if not mask.any():
        return rgb
    ys, xs = np.where(mask)
    return rgb.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def stitch_sprite_sheet(
    images: List[Image.Image],
    cols: int = 4,
    rows: int = 4,
    sheet_size: int = 2048,
    padding_ratio: float = 0.10,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    auto_trim: bool = True,
) -> Image.Image:
    """Stitch individual sticker images into a clean, zero-grid-line NxM sprite sheet."""
    cell_w = sheet_size // cols
    cell_h = sheet_size // rows
    pad_x = int(cell_w * padding_ratio)
    pad_y = int(cell_h * padding_ratio)
    inner_w = max(1, cell_w - 2 * pad_x)
    inner_h = max(1, cell_h - 2 * pad_y)

    sheet = Image.new("RGB", (sheet_size, sheet_size), bg_color)

    for idx, raw_img in enumerate(images[: cols * rows]):
        r = idx // cols
        c = idx % cols

        item = trim_near_white(raw_img) if auto_trim else raw_img.convert("RGB")
        iw, ih = item.size
        scale = min(inner_w / max(iw, 1), inner_h / max(ih, 1))
        nw = max(1, round(iw * scale))
        nh = max(1, round(ih * scale))
        item = item.resize((nw, nh), Image.Resampling.LANCZOS)

        offset_x = c * cell_w + (cell_w - nw) // 2
        offset_y = r * cell_h + (cell_h - nh) // 2
        sheet.paste(item, (offset_x, offset_y))

    return sheet
