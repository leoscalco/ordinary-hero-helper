from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import logging
import shutil
import hashlib

from PIL import Image

from comfy_client import ComfyClient
from mask_utils import compute_piece_only, save_png, stage_filename, save_mask_overlay
from specs import (
    CLASSES,
    EQUIPMENT_ORDER,
    MATERIAL_ORDER,
    Paths,
    build_negative_prompt,
    build_positive_prompt,
    stage_seed,
)


def build_inpaint_workflow(
    *,
    ckpt_name: str,
    base_image_name: str,
    mask_image_name: str,
    positive: str,
    negative: str,
    seed: int,
    steps: int = 26,
    cfg: float = 6.5,
    denoise: float = 0.55,
    grow_mask_by: int = 4,
    sampler_name: str = "euler",
    scheduler: str = "normal",
) -> Dict:
    logging.debug(
        "build_inpaint_workflow ckpt=%s base=%s mask=%s seed=%s steps=%s cfg=%s denoise=%s grow=%s",
        ckpt_name,
        base_image_name,
        mask_image_name,
        seed,
        steps,
        cfg,
        denoise,
        grow_mask_by,
    )
    base_name = base_image_name
    mask_name = mask_image_name

    # Node names kept simple to make it easy to fetch from history
    return {
        "ckpt": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt_name},
        },
        "load_base": {
            "class_type": "LoadImage",
            "inputs": {"image": base_name},
        },
        "load_mask": {
            "class_type": "LoadImageMask",
            "inputs": {"image": mask_name, "channel": "red"},
        },
        "enc": {
            "class_type": "VAEEncodeForInpaint",
            "inputs": {
                "vae": ["ckpt", 2],
                "pixels": ["load_base", 0],
                "mask": ["load_mask", 0],
                "grow_mask_by": grow_mask_by,
            },
        },
        "pos": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive, "clip": ["ckpt", 1]},
        },
        "neg": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["ckpt", 1]},
        },
        "sampler": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise,
                "model": ["ckpt", 0],
                "positive": ["pos", 0],
                "negative": ["neg", 0],
                "latent_image": ["enc", 0],
            },
        },
        "decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]},
        },
        "save": {
            "class_type": "SaveImage",
            "inputs": {"images": ["decode", 0], "filename_prefix": "stage"},
        },
    }


def generate_for_class_and_material(
    *,
    client: ComfyClient,
    paths: Paths,
    class_name: str,
    material: str,
    ckpt_name: str,
    masks_root: Path,
    pieces: bool = True,
    steps: int = 26,
    cfg: float = 6.5,
    denoise: float = 0.55,
    timeout: int = 600,
) -> Path:
    log = logging.getLogger("orchestrator")
    out_dirs = paths.out_dirs(class_name, material)
    stages_dir = out_dirs["stages"]
    pieces_dir = out_dirs["pieces"]

    # Determine starting image: previous material's final or class base
    base_image_path = paths.base_image_for_class(class_name)
    if not base_image_path.exists():
        raise FileNotFoundError(f"Missing base image for {class_name}: {base_image_path}")

    log.info("Class=%s Material=%s → stages dir=%s pieces dir=%s", class_name, material, stages_dir, pieces_dir)
    # ComfyUI LoadImage/LoadImageMask require files in its input directory
    comfy_input = paths.repo_root / "ComfyUI" / "input"
    comfy_input.mkdir(parents=True, exist_ok=True)
    log.debug("ComfyUI input dir: %s", comfy_input)

    last_stage_image: Image.Image | None = None
    last_stage_path: Path | None = None

    negative = build_negative_prompt()

    for idx, stage in enumerate(EQUIPMENT_ORDER):
        mask_path = paths.mask_for_stage(stage)
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask for stage '{stage}': {mask_path}")

        positive = build_positive_prompt(class_name=class_name, material=material, stage=stage)
        seed = stage_seed(class_name, idx)

        log.info("Stage %s (%02d) | base=%s mask=%s seed=%s", stage, idx + 1, base_image_path, mask_path, seed)
        log.debug("Positive: %s", positive)
        # Copy required assets into ComfyUI/input and reference by filename
        # Cache-bust ComfyUI input filenames with content hashes to avoid stale loads
        def _hash(p: Path) -> str:
            h = hashlib.md5()
            h.update(p.read_bytes())
            return h.hexdigest()[:8]
        base_hash = _hash(base_image_path)
        mask_hash = _hash(mask_path)
        base_name = f"base_{class_name}_{material}_{idx:02d}_{base_hash}.png"
        mask_name = f"mask_{stage}_{mask_hash}.png"
        # Upload via API to ensure ComfyUI indexes the files in its input list
        client.upload_image_to_input(base_image_path, dest_name=base_name)
        client.upload_image_to_input(mask_path, dest_name=mask_name)
        log.debug("Copied base→%s mask→%s", comfy_input / base_name, comfy_input / mask_name)

        # Save a debug overlay once per stage to verify mask alignment
        debug_overlay = stages_dir / f"{idx+1:02d}_{stage}_mask_overlay.png"
        save_mask_overlay(base_image_path, mask_path, debug_overlay)

        prompt = build_inpaint_workflow(
            ckpt_name=ckpt_name,
            base_image_name=base_name,
            mask_image_name=mask_name,
            positive=positive,
            negative=negative,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
        )

        log.debug("Submitting prompt to ComfyUI with %d nodes", len(prompt))
        node_images = client.run(prompt, client_id=f"{class_name}-{material}-{stage}", timeout_s=timeout)
        # Prefer 'save' node output
        images = node_images.get("save") or node_images.get("decode")
        if not images:
            raise RuntimeError("Comfy returned no images for this stage")

        current_image = images[0]

        stage_fname = stage_filename(idx, stage)
        stage_out_path = stages_dir / stage_fname
        save_png(current_image, stage_out_path)
        log.info("Saved stage → %s", stage_out_path)

        if pieces:
            if last_stage_image is None:
                # piece vs. base image
                base_img = Image.open(base_image_path).convert("RGBA")
                piece = compute_piece_only(previous_image=base_img, current_image=current_image)
            else:
                piece = compute_piece_only(previous_image=last_stage_image, current_image=current_image)
            piece_out_path = pieces_dir / stage_fname
            save_png(piece, piece_out_path)
            log.debug("Saved piece → %s", piece_out_path)

        last_stage_image = current_image
        last_stage_path = stage_out_path
        base_image_path = stage_out_path  # cumulative inpainting

    assert last_stage_path is not None
    return last_stage_path


def generate_library(
    *,
    repo_root: Path,
    classes: Iterable[str] = CLASSES,
    materials: Iterable[str] = MATERIAL_ORDER,
    ckpt_name: str = "v1-5-pruned-emaonly.safetensors",
    server: str = "http://127.0.0.1:8188",
    pieces: bool = True,
    steps: int = 26,
    cfg: float = 6.5,
    denoise: float = 0.55,
    timeout: int = 600,
) -> None:
    paths = Paths.default(repo_root)
    client = ComfyClient(base_url=server)

    last_final_by_class: Dict[str, Path | None] = {c: None for c in classes}

    for class_name in classes:
        # Ensure base image exists for each class; fallback to base_body.png if available
        base_target = paths.base_image_for_class(class_name)
        if not base_target.exists():
            fallback = paths.repo_root / "base_body.png"
            if fallback.exists():
                base_target.parent.mkdir(parents=True, exist_ok=True)
                base_target.write_bytes(fallback.read_bytes())
                logging.getLogger("orchestrator").info(
                    "Provisioned base image for %s from %s → %s",
                    class_name,
                    fallback,
                    base_target,
                )
            else:
                raise FileNotFoundError(
                    f"Missing base image for {class_name}: {base_target} and fallback {fallback}"
                )
        previous_final: Path | None = None
        for material in materials:
            # Start each material from the previous material's final stage if it exists
            if previous_final is not None:
                # Use previous_final as the base image by copying it to the class base temporarily
                # to maintain the same input path contract for the workflow
                paths.base_image_for_class(class_name).write_bytes(previous_final.read_bytes())

            final_path = generate_for_class_and_material(
                client=client,
                paths=paths,
                class_name=class_name,
                material=material,
                ckpt_name=ckpt_name,
                masks_root=paths.masks_root,
                pieces=pieces,
                steps=steps,
                cfg=cfg,
                denoise=denoise,
                timeout=timeout,
            )
            previous_final = final_path


