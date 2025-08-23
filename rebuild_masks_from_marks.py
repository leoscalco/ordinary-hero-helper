from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from mask_utils import save_png


def load_rgba(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    return np.asarray(img)


def threshold_color(img: np.ndarray, target: Tuple[int, int, int], tol: int = 45) -> np.ndarray:
    rgb = img[..., :3].astype(np.int16)
    tgt = np.array(target, dtype=np.int16).reshape((1, 1, 3))
    diff = np.max(np.abs(rgb - tgt), axis=-1)
    return (diff <= tol).astype(np.uint8)


def bboxes_from_mask(mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return []
    # group rows into contiguous bands to separate distant rectangles
    rows = np.unique(ys)
    bands: List[Tuple[int, int]] = []
    start = rows[0]
    prev = rows[0]
    for r in rows[1:]:
        if r - prev > 10:
            bands.append((start, prev))
            start = r
        prev = r
    bands.append((start, prev))

    bboxes: List[Tuple[int, int, int, int]] = []
    for (r0, r1) in bands:
        band_mask = np.zeros_like(mask)
        band_mask[r0 : r1 + 1, :] = mask[r0 : r1 + 1, :]
        bys, bxs = np.where(band_mask > 0)
        if bys.size == 0:
            continue
        y0, y1 = int(bys.min()), int(bys.max())
        x0, x1 = int(bxs.min()), int(bxs.max())
        bboxes.append((x0, y0, x1, y1))
    return bboxes


def fill_rect(img: np.ndarray, rect: Tuple[int, int, int, int], margin: int = 4) -> None:
    x0, y0, x1, y1 = rect
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(img.shape[1] - 1, x1 + margin)
    y1 = min(img.shape[0] - 1, y1 + margin)
    img[y0 : y1 + 1, x0 : x1 + 1, :] = [255, 255, 255, 255]


def make_blank(size: Tuple[int, int]) -> np.ndarray:
    h, w = size
    return np.zeros((h, w, 4), dtype=np.uint8)


def main() -> None:
    repo = Path(__file__).parent.resolve()
    marks_path = repo / "base_body_marks.png"
    if not marks_path.exists():
        raise FileNotFoundError(f"Missing marks image: {marks_path}")

    arr = load_rgba(marks_path)
    H, W = arr.shape[:2]

    color_to_name: Dict[Tuple[int, int, int], str] = {
        (0, 255, 0): "boots",      # green
        (0, 0, 255): "gloves",     # blue
        (255, 0, 255): "pink",     # magenta used for chest and pants
        (255, 165, 0): "helmet_orange",  # orange
        (255, 255, 0): "weapon",    # yellow
    }

    # Compute masks for each color
    masks: Dict[str, np.ndarray] = {}
    for rgb, cname in color_to_name.items():
        m = threshold_color(arr, rgb, tol=80)
        masks[cname] = m

    out_dir = repo / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Boots
    boots_boxes = bboxes_from_mask(masks["boots"])
    boots_img = make_blank((H, W))
    for r in boots_boxes:
        fill_rect(boots_img, r)
    save_png(Image.fromarray(boots_img, "RGBA"), out_dir / "boots.png")

    # Gloves (both sides merged)
    gloves_boxes = bboxes_from_mask(masks["gloves"])
    gloves_img = make_blank((H, W))
    for r in gloves_boxes:
        fill_rect(gloves_img, r)
    save_png(Image.fromarray(gloves_img, "RGBA"), out_dir / "gloves.png")

    # Helmet (orange)
    # Orange may vary; combine with any strong red/yellow overlap as backup
    helmet_boxes = bboxes_from_mask(masks["helmet_orange"]) or []
    helmet_img = make_blank((H, W))
    for r in helmet_boxes:
        fill_rect(helmet_img, r)
    save_png(Image.fromarray(helmet_img, "RGBA"), out_dir / "helmet.png")

    # Weapon (yellow)
    weapon_boxes = bboxes_from_mask(masks["weapon"]) or []
    weapon_img = make_blank((H, W))
    for r in weapon_boxes:
        fill_rect(weapon_img, r)
    save_png(Image.fromarray(weapon_img, "RGBA"), out_dir / "weapon.png")

    # Pink → chest and pants; split by vertical bands (top=chest, bottom=pants)
    pink_boxes = bboxes_from_mask(masks["pink"])  # likely two boxes
    # Sort by vertical position
    pink_boxes = sorted(pink_boxes, key=lambda r: (r[1] + r[3]) / 2.0)
    chest_img = make_blank((H, W))
    pants_img = make_blank((H, W))
    if len(pink_boxes) >= 1:
        fill_rect(chest_img, pink_boxes[0])
    if len(pink_boxes) >= 2:
        fill_rect(pants_img, pink_boxes[1])
    # If only one was detected, assume lower is pants if center_y > H/2
    if len(pink_boxes) == 1:
        cy = (pink_boxes[0][1] + pink_boxes[0][3]) / 2.0
        if cy > H / 2:
            pants_img = chest_img
            chest_img = make_blank((H, W))
    save_png(Image.fromarray(chest_img, "RGBA"), out_dir / "chest.png")
    save_png(Image.fromarray(pants_img, "RGBA"), out_dir / "pants.png")

    print(f"Masks updated in {out_dir}")


if __name__ == "__main__":
    main()


