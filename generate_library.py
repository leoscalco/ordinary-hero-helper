from __future__ import annotations

import argparse
from pathlib import Path
import logging

from orchestrator import generate_library
from specs import CLASSES, MATERIAL_ORDER


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate chibi RPG character library via ComfyUI inpainting")
    p.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server base URL")
    p.add_argument(
        "--ckpt",
        default="cartoonxl_v10.safetensors",
        help="Checkpoint file name available in ComfyUI/models/checkpoints",
    )
    p.add_argument(
        "--classes",
        default=",".join(CLASSES),
        help="Comma-separated list of classes (default: Warrior,Mage,Archer)",
    )
    p.add_argument(
        "--materials",
        default=",".join(MATERIAL_ORDER),
        help="Comma-separated list of materials in order",
    )
    p.add_argument("--pieces", action="store_true", help="Also save isolated piece-only PNGs")
    p.add_argument("--steps", type=int, default=20, help="Sampling steps per stage (debug: 6-12)")
    p.add_argument("--cfg", type=float, default=6.5, help="CFG scale")
    p.add_argument("--denoise", type=float, default=0.55, help="Denoise strength for inpaint")
    p.add_argument("--timeout", type=int, default=600, help="Seconds to wait per stage before failing")
    p.add_argument(
        "--loglevel",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.loglevel),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    materials = [m.strip() for m in args.materials.split(",") if m.strip()]

    repo_root = Path(__file__).parent.resolve()
    logging.info(
        "Starting generation | server=%s ckpt=%s pieces=%s classes=%s materials=%s",
        args.server,
        args.ckpt,
        args.pieces,
        classes,
        materials,
    )
    generate_library(
        repo_root=repo_root,
        classes=classes,
        materials=materials,
        ckpt_name=args.ckpt,
        server=args.server,
        pieces=args.pieces,
        steps=args.steps,
        cfg=args.cfg,
        denoise=args.denoise,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()


