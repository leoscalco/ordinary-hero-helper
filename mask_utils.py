from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def ensure_rgba(image: Image.Image) -> Image.Image:
    return image.convert("RGBA")


def load_image(path: Path) -> Image.Image:
    img = Image.open(path)
    return ensure_rgba(img)


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def compute_piece_only(previous_image: Image.Image, current_image: Image.Image, threshold: int = 2) -> Image.Image:
    """
    Returns an RGBA image with only the newly added pixels from current_image compared to previous_image.

    - Keeps pixels where any RGB channel differs by > threshold
    - Preserves the alpha of the current image for those pixels; sets others fully transparent
    """
    prev_rgba = ensure_rgba(previous_image)
    curr_rgba = ensure_rgba(current_image)

    if prev_rgba.size != curr_rgba.size:
        curr_rgba = curr_rgba.resize(prev_rgba.size, Image.NEAREST)

    prev_arr = np.asarray(prev_rgba).astype(np.int16)
    curr_arr = np.asarray(curr_rgba).astype(np.int16)

    rgb_prev = prev_arr[..., :3]
    rgb_curr = curr_arr[..., :3]
    alpha_curr = curr_arr[..., 3]

    diff = np.max(np.abs(rgb_curr - rgb_prev), axis=-1)
    mask = (diff > threshold) & (alpha_curr > 0)

    out = np.zeros_like(curr_arr, dtype=np.uint8)
    out[..., :3] = curr_arr[..., :3]
    out[..., 3] = np.where(mask, alpha_curr, 0)

    return Image.fromarray(out, mode="RGBA")


def stage_filename(index_zero_based: int, stage: str) -> str:
    return f"{index_zero_based + 1:02d}_{stage}.png"


def save_mask_overlay(base_image_path: Path, mask_image_path: Path, out_path: Path, alpha: int = 120) -> None:
    """
    Create a debug overlay to verify that the mask covers the intended area on the base image.

    - Uses the mask's red channel as the mask source
    - Draws a semi-transparent red overlay where mask > 0
    """
    base = load_image(base_image_path).convert("RGBA")
    mask_img = Image.open(mask_image_path).convert("RGBA")
    if mask_img.size != base.size:
        mask_img = mask_img.resize(base.size, Image.NEAREST)

    mask_arr = np.asarray(mask_img)
    red = mask_arr[..., 0]
    overlay = Image.new("RGBA", base.size, (255, 0, 0, 0))
    overlay_arr = np.array(overlay, copy=True)
    overlay_arr[red > 0] = [255, 0, 0, alpha]
    overlay = Image.fromarray(overlay_arr, "RGBA")

    composite = Image.alpha_composite(base, overlay)
    save_png(composite, out_path)


