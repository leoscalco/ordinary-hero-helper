from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


CLASSES: List[str] = ["Warrior", "Mage", "Archer"]

EQUIPMENT_ORDER: List[str] = [
    "boots",
    "pants",
    "chest",  # robe for Mage; body armor for Warrior/Archer
    "gloves",
    "helmet",
    "weapon",  # sword/staff/bow
]

MATERIAL_ORDER: List[str] = [
    "Leather",
    "Iron",
    "Copper",
    "Silver",
    "Gold",
    "Diamond",
    "Mithril",
]

WEAPON_BY_CLASS: Dict[str, str] = {
    "Warrior": "sword",
    "Mage": "staff",
    "Archer": "bow",
}

CHEST_BY_CLASS: Dict[str, str] = {
    "Warrior": "body armor",
    "Mage": "robe",
    "Archer": "body armor",
}

# Stable identity seeds per class; stages will derive deterministic offsets from these
IDENTITY_SEED_BY_CLASS: Dict[str, int] = {
    "Warrior": 148311,
    "Mage": 202311,
    "Archer": 314159,
}


@dataclass(frozen=True)
class Paths:
    repo_root: Path
    base_root: Path
    masks_root: Path
    out_root: Path

    @staticmethod
    def default(repo_root: Path) -> "Paths":
        return Paths(
            repo_root=repo_root,
            base_root=repo_root / "assets" / "base",  # expected: assets/base/<Class>.png
            masks_root=repo_root / "masks",  # expected: masks/<stage>.png
            out_root=repo_root / "out",
        )

    def base_image_for_class(self, class_name: str) -> Path:
        return self.base_root / f"{class_name}.png"

    def mask_for_stage(self, stage: str) -> Path:
        return self.masks_root / f"{stage}.png"

    def out_dirs(self, class_name: str, material: str) -> Dict[str, Path]:
        stages = self.out_root / class_name / material / "stages"
        pieces = self.out_root / class_name / material / "pieces"
        stages.mkdir(parents=True, exist_ok=True)
        pieces.mkdir(parents=True, exist_ok=True)
        return {"stages": stages, "pieces": pieces}


def build_positive_prompt(class_name: str, material: str, stage: str) -> str:
    weapon = WEAPON_BY_CLASS[class_name]
    chest_name = CHEST_BY_CLASS[class_name]

    # cumulative description up to the current stage
    order = EQUIPMENT_ORDER
    included: List[str] = []
    for item in order:
        if item == "weapon":
            included.append(f"{material} {weapon}")
        elif item == "chest":
            included.append(f"{material} {chest_name}")
        else:
            included.append(f"{material} {item}")
        if item == stage:
            break

    parts = ", ".join(included)

    style = (
        "masterpiece, best quality, 2D chibi RPG fantasy, mobile game asset, vibrant, "
        "clean outlines, soft shading, single character, full body, front view, neutral idle pose, consistent proportions"
    )

    return (
        f"{style}. {class_name} wearing {parts}. symmetrical, centered composition, plain light background"
    )


def build_negative_prompt() -> str:
    return (
        "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet, "
        "extra limbs, deformed, mutilated, cropped, multiple characters, busy background"
    )


def stage_seed(class_name: str, stage_index: int) -> int:
    base = IDENTITY_SEED_BY_CLASS[class_name]
    # Stable but distinct per stage
    return base + (stage_index + 1) * 997


