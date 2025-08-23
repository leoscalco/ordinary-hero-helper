from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from mask_utils import save_mask_overlay, save_png


def to_rgba_array(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def threshold_green(img: np.ndarray, tol: int = 60) -> np.ndarray:
    r, g, b = img[..., 0].astype(np.int16), img[..., 1].astype(np.int16), img[..., 2].astype(np.int16)
    # green dominant and reasonably bright
    return ((g - r > tol // 2) & (g - b > tol // 2) & (g > 80)).astype(np.uint8)


def bboxes(mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Return bounding boxes for all connected components in a binary mask.

    Uses a simple 4-neighborhood flood-fill; sufficient for small 512×512 masks.
    """
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: List[Tuple[int, int, int, int]] = []

    for y in range(h):
        row = mask[y]
        for x in np.where(row > 0)[0]:
            if visited[y, x]:
                continue
            # BFS
            stack = [(y, x)]
            visited[y, x] = True
            y0 = y1 = y
            x0 = x1 = x
            while stack:
                cy, cx = stack.pop()
                if cy < y0: y0 = cy
                if cy > y1: y1 = cy
                if cx < x0: x0 = cx
                if cx > x1: x1 = cx
                for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            boxes.append((x0, y0, x1, y1))
    return boxes


def rect_mask_from_marks(marks_path: Path, size: Tuple[int, int], margin: int = 4) -> Image.Image:
    H, W = size
    arr = to_rgba_array(marks_path)
    if arr.shape[0] != H or arr.shape[1] != W:
        arr = np.asarray(Image.fromarray(arr).resize((W, H), Image.NEAREST))
    m = threshold_green(arr)
    rects = bboxes(m)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    for (x0, y0, x1, y1) in rects:
        x0 = max(0, x0 - margin); y0 = max(0, y0 - margin)
        x1 = min(W - 1, x1 + margin); y1 = min(H - 1, y1 + margin)
        out[y0:y1 + 1, x0:x1 + 1, :] = [255, 255, 255, 255]
    return Image.fromarray(out, "RGBA")


def main() -> None:
    repo = Path(__file__).parent.resolve()
    base = repo / "base_body.png"
    if not base.exists():
        for alt in [repo / "assets" / "base" / name for name in ["Warrior.png", "Mage.png", "Archer.png"]]:
            if alt.exists():
                base = alt
                break
    if not base.exists():
        raise FileNotFoundError(f"Missing base_body.png (or assets/base/<Class>.png). Looked at: {base}")

    H, W = Image.open(base).size[1], Image.open(base).size[0]

    out_dir = repo / "out" / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    masks_dir = repo / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    # Prefer per-layer marks if present
    stage_to_marks: Dict[str, Path] = {
        "boots": repo / "base_body_boots.png",
        "pants": repo / "base_body_pants.png",
        "chest": repo / "base_body_chest.png",
        "gloves": repo / "base_body_gloves.png",
        "helmet": repo / "base_body_helmet.png",
        "weapon": repo / "base_body_weapon.png",
    }

    any_marks = any(p.exists() for p in stage_to_marks.values())
    if any_marks:
        for stage, marks_path in stage_to_marks.items():
            if not marks_path.exists():
                continue
            mask_img = rect_mask_from_marks(marks_path, size=(H, W))
            mask_path = masks_dir / f"{stage}.png"
            save_png(mask_img, mask_path)
            overlay_path = out_dir / f"overlay_{stage}.png"
            save_mask_overlay(base, mask_path, overlay_path)
            print(f"Wrote {overlay_path} and {mask_path}")
        return

    # Fallback: overlay existing masks folder
    mask_paths: List[Path] = sorted(p for p in masks_dir.glob("*.png"))
    if not mask_paths:
        raise FileNotFoundError(f"No PNG masks found in {masks_dir}")
    for mp in mask_paths:
        out_path = out_dir / f"overlay_{mp.stem}.png"
        save_mask_overlay(base, mp, out_path)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()


