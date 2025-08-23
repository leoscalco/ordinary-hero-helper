from __future__ import annotations

from pathlib import Path
from typing import List

from mask_utils import save_mask_overlay


def main() -> None:
    repo = Path(__file__).parent.resolve()
    base = repo / "base_body.png"
    if not base.exists():
        # fallback to any class base if present
        for alt in [repo / "assets" / "base" / name for name in ["Warrior.png", "Mage.png", "Archer.png"]]:
            if alt.exists():
                base = alt
                break
    if not base.exists():
        raise FileNotFoundError(f"Missing base_body.png (or assets/base/<Class>.png). Looked at: {base}")

    masks_dir = repo / "masks"
    if not masks_dir.exists():
        raise FileNotFoundError(f"Missing masks directory: {masks_dir}")

    out_dir = repo / "out" / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_paths: List[Path] = sorted(p for p in masks_dir.glob("*.png"))
    if not mask_paths:
        raise FileNotFoundError(f"No PNG masks found in {masks_dir}")

    for mp in mask_paths:
        out_path = out_dir / f"overlay_{mp.stem}.png"
        save_mask_overlay(base, mp, out_path)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()


