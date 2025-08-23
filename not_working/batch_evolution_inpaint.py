import requests
import json
import uuid
import time
import io
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageChops, ImageFilter
from rembg import remove

# -------------------------
# Configuration (overridden by CLI)
# -------------------------
COMFY_HOST = "127.0.0.1:8188"
COMFY_URL = f"http://{COMFY_HOST}"
CLIENT_ID = str(uuid.uuid4())

CKPT_NAME = "cartoonxl_v10.safetensors"
WIDTH, HEIGHT = 768, 768
STEPS, CFG = 25, 7.0
SAMPLER, SCHEDULER = "dpmpp_2m_sde_gpu", "karras"
INPAINT_DENOISE = 0.55
TIMEOUT_S = 300

BASE_BODY_PATH = Path("base_body.png")
OUT_ROOT = Path("out_inpaint")

# Classes and equipment prompts
CLASSES: Dict[str, Dict[str, str]] = {
    "Warrior": {
        "style": "Bulky armor, heavy plates, heroic silhouette",
        "weapon": "one-handed sword",
        "chest": "heavy plate body armor",
        "helmet": "full metal helmet"
    },
    "Mage": {
        "style": "Flowing robes, mystical runes, arcane motifs",
        "weapon": "wizard staff",
        "chest": "flowing robe",
        "helmet": "pointed wizard hat"
    },
    "Archer": {
        "style": "Light armor, cloak optional, quiver, agile silhouette",
        "weapon": "recurve bow",
        "chest": "light leather body armor",
        "helmet": "leather hood"
    },
}

MATERIALS: List[Tuple[str, str]] = [
    ("Leather", "brown stitched leather, simple, matte"),
    ("Iron", "steel iron plates, gray metallic, rugged"),
    ("Copper", "reddish copper metal, rustic hammered"),
    ("Silver", "shiny silver metal, elegant finish"),
    ("Gold", "bright golden metal, ornate engravings"),
    ("Diamond", "blue crystalline accents, magical shine"),
    ("Mithril", "silver-blue glow, mystical aura"),
]

STAGES: List[Tuple[str, List[str]]] = [
    ("01_underpants", []),
    ("02_boots", ["boots"]),
    ("03_pants", ["boots", "pants"]),
    ("04_chest", ["boots", "pants", "chest"]),
    ("05_gloves", ["boots", "pants", "chest", "gloves"]),
    ("06_helmet", ["boots", "pants", "chest", "gloves", "helmet"]),
    ("07_weapon", ["boots", "pants", "chest", "gloves", "helmet", "weapon"]),
]

# LoRA specs (name, strength_model, strength_clip) – populated from CLI in main()
LORAS: List[Tuple[str, float, float]] = []

# -------------------------
# CLI
# -------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=None, help="Checkpoint filename under ComfyUI/models/checkpoints")
    p.add_argument("--denoise", type=float, default=None, help="Inpaint denoise (0.45~0.65 recommended)")
    p.add_argument("--force", action="store_true", help="Force regeneration: delete out_inpaint and regenerate base")
    p.add_argument("--force-base", action="store_true", help="Regenerate base_body.png even if present")
    p.add_argument("--classes", type=str, default=None, help="Comma list to restrict classes e.g. Warrior,Mage")
    p.add_argument("--materials", type=str, default=None, help="Comma list to restrict materials e.g. Leather,Iron")
    p.add_argument("--lora", action="append", default=None, help="LoRA spec: name[:strength_model[:strength_clip]]; repeatable")
    return p.parse_args()

# -------------------------
# ComfyUI helpers
# -------------------------

def _post(path: str, payload: dict):
    r = requests.post(f"{COMFY_URL}{path}", json=payload)
    r.raise_for_status()
    return r.json()


def _get(path: str, params=None):
    r = requests.get(f"{COMFY_URL}{path}", params=params)
    r.raise_for_status()
    return r


def wait_for_server(url: str, timeout: int = 60) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            if requests.get(url).status_code == 200:
                return True
        except requests.exceptions.ConnectionError:
            time.sleep(1)
    return False


def queue_and_wait(workflow: dict, timeout: int = TIMEOUT_S) -> Image.Image | None:
    data = {"prompt": workflow["prompt"], "client_id": CLIENT_ID}
    resp = _post("/prompt", data)
    pid = resp.get("prompt_id")
    start = time.time()
    while time.time() - start < timeout:
        hist = _get(f"/history/{pid}").json()
        if pid in hist and hist[pid].get("outputs"):
            outputs = hist[pid]["outputs"]
            for node_id, node_out in outputs.items():
                if "images" in node_out:
                    img_meta = node_out["images"][0]
                    img_bytes = _get("/view", img_meta).content
                    return Image.open(io.BytesIO(img_bytes))
            return None
        time.sleep(2)
    return None

# -------------------------
# Workflows
# -------------------------

def wf_txt2img(positive: str, negative: str, seed: int) -> dict:
    nodes = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
    }
    last_model = ["ckpt", 0]
    last_clip = ["ckpt", 1]
    # Insert LoRAs if configured
    if LORAS:
        prev_idx = 0
        for i, (lname, sm, sc) in enumerate(LORAS):
            key = f"lora_{i}"
            nodes[key] = {"class_type": "LoraLoader", "inputs": {
                "model": last_model, "clip": last_clip,
                "lora_name": lname, "strength_model": sm, "strength_clip": sc
            }}
            last_model = [key, 0]
            last_clip = [key, 1]

    nodes.update({
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": last_clip}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": last_clip}},
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
        "ks": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0,
            "model": last_model, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0]
        }},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "_tmp_base"}}
    })
    return {"prompt": nodes}


def wf_inpaint(image_path: Path, mask_path: Path, positive: str, negative: str, seed: int) -> dict:
    abs_img = str(image_path.resolve())
    abs_mask = str(mask_path.resolve())
    nodes = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
    }
    last_model = ["ckpt", 0]
    last_clip = ["ckpt", 1]
    if LORAS:
        for i, (lname, sm, sc) in enumerate(LORAS):
            key = f"lora_{i}"
            nodes[key] = {"class_type": "LoraLoader", "inputs": {
                "model": last_model, "clip": last_clip,
                "lora_name": lname, "strength_model": sm, "strength_clip": sc
            }}
            last_model = [key, 0]
            last_clip = [key, 1]

    nodes.update({
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": last_clip}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": last_clip}},
        "img": {"class_type": "LoadImage", "inputs": {"image": abs_img}},
        "mask_img": {"class_type": "LoadImage", "inputs": {"image": abs_mask}},
        "mask": {"class_type": "ImageToMask", "inputs": {"image": ["mask_img", 0], "channel": "red"}},
        "enc": {"class_type": "VAEEncodeForInpaint", "inputs": {"pixels": ["img", 0], "mask": ["mask", 0], "grow_mask_by": 2, "vae": ["ckpt", 2]}},
        "ks": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": INPAINT_DENOISE,
            "model": last_model, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["enc", 0]
        }},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "_tmp_stage"}}
    })
    return {"prompt": nodes}

# -------------------------
# Image helpers
# -------------------------

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def deterministic_seed(*parts: str) -> int:
    s = "|".join(parts)
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % (2**32)


def create_piece_mask(piece: str) -> Image.Image:
    mask = Image.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(mask)
    boxes = {
        "boots": [(WIDTH*0.3, HEIGHT*0.8), (WIDTH*0.7, HEIGHT*0.98)],
        "pants": [(WIDTH*0.3, HEIGHT*0.5), (WIDTH*0.7, HEIGHT*0.85)],
        "chest": [(WIDTH*0.25, HEIGHT*0.25), (WIDTH*0.75, HEIGHT*0.60)],
        "gloves": [(WIDTH*0.10, HEIGHT*0.40), (WIDTH*0.30, HEIGHT*0.70), (WIDTH*0.70, HEIGHT*0.40), (WIDTH*0.90, HEIGHT*0.70)],
        "helmet": [(WIDTH*0.30, HEIGHT*0.02), (WIDTH*0.70, HEIGHT*0.30)],
        "weapon": [(WIDTH*0.70, HEIGHT*0.30), (WIDTH*0.95, HEIGHT*0.85)],
    }
    if piece == "gloves":
        draw.rectangle(boxes[piece][0:2], fill=255)
        draw.rectangle(boxes[piece][2:4], fill=255)
    else:
        draw.rectangle(boxes[piece], fill=255)
    return mask


def combine_inpaint_with_base(base_img: Image.Image, inpaint_result: Image.Image, mask: Image.Image) -> Image.Image:
    base = base_img.convert("RGBA").resize((WIDTH, HEIGHT))
    res = inpaint_result.convert("RGBA").resize((WIDTH, HEIGHT))
    m = mask.convert("L").resize((WIDTH, HEIGHT))
    composed = base.copy()
    composed.paste(res, (0, 0), m)
    return composed


def extract_piece_delta_simple(inpaint_result: Image.Image, mask: Image.Image) -> tuple[Image.Image | None, Image.Image | None]:
    res = inpaint_result.convert("RGBA").resize((WIDTH, HEIGHT))
    m = mask.convert("L").resize((WIDTH, HEIGHT))
    delta_full = Image.new("RGBA", (WIDTH, HEIGHT))
    delta_full.paste(res, (0, 0), m)
    bbox = delta_full.getbbox()
    if not bbox:
        return None, None
    return delta_full, delta_full.crop(bbox)


def remove_bg(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    cut = Image.open(io.BytesIO(remove(buf.getvalue())))
    out = Image.new("RGBA", rgb.size)
    out.paste(rgb, mask=cut.getchannel("A"))
    return out

# -------------------------
# Main
# -------------------------

def main():
    global CKPT_NAME, INPAINT_DENOISE, LORAS
    args = parse_args()
    if args.ckpt:
        CKPT_NAME = args.ckpt
    if args.denoise is not None:
        INPAINT_DENOISE = float(args.denoise)

    selected_classes = None
    if args.classes:
        selected_classes = set([c.strip() for c in args.classes.split(',') if c.strip()])
    selected_materials = None
    if args.materials:
        selected_materials = set([m.strip() for m in args.materials.split(',') if m.strip()])

    if not wait_for_server(COMFY_URL, 60):
        print("ComfyUI server not available.")
        return

    if args.force and OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    ensure_dir(OUT_ROOT)

    # Step 1: Base body
    if args.force_base and BASE_BODY_PATH.exists():
        BASE_BODY_PATH.unlink()
    if not BASE_BODY_PATH.exists():
        print("Generating base body...")
        pos = "chibi, male character, 2d game asset, neutral training outfit (bodysuit/shorts), idle pose, front view, clean outlines, soft shading, transparent background, consistent proportions"
        neg = "text, watermark, signature, armor, weapon, accessories, hands fused, extra limbs, 3d, photo, realistic, watermark, logo"
        print("[PROMPT:BASE]")
        print(f"[+] {pos}")
        print(f"[-] {neg}")
        print(f"[CKPT] {CKPT_NAME}  [LORAS] {LORAS}")
        print(f"[KS] steps={STEPS} cfg={CFG} sampler={SAMPLER} sched={SCHEDULER}")
        base_img = queue_and_wait(wf_txt2img(pos, neg, deterministic_seed("base_body")))
        if not base_img:
            print("Failed to generate base body.")
            return
        base_img = remove_bg(base_img)
        base_img.save(BASE_BODY_PATH)
        print(f"Saved {BASE_BODY_PATH}")
    else:
        print(f"Using existing {BASE_BODY_PATH}")

    current_base = Image.open(BASE_BODY_PATH).convert("RGBA").resize((WIDTH, HEIGHT))
    current_base_path = OUT_ROOT / "_tmp_base.png"
    ensure_dir(current_base_path.parent)
    current_base.save(current_base_path)

    # Step 2: Evolution loops
    # Parse loras from CLI
    LORAS = []
    if args.lora:
        for spec in args.lora:
            parts = spec.split(":")
            name = parts[0]
            sm = float(parts[1]) if len(parts) > 1 and parts[1] else 0.8 # Default to 0.8 if not specified
            sc = float(parts[2]) if len(parts) > 2 and parts[2] else 0.8 # Default to 0.8 if not specified
            LORAS.append((name, sm, sc))

    for class_name, meta in CLASSES.items():
        if selected_classes and class_name not in selected_classes:
            continue
        for material_name, material_desc in MATERIALS:
            if selected_materials and material_name not in selected_materials:
                continue
            print(f"\n=== Class={class_name} | Material={material_name} ===")
            combo_dir = OUT_ROOT / class_name / material_name
            stages_dir = combo_dir / "stages"
            pieces_dir = combo_dir / "pieces"
            ensure_dir(stages_dir); ensure_dir(pieces_dir)

            # Stage 01: save the base
            stage_before = current_base.copy()
            stage01 = stages_dir / "01_underpants.png"
            stage_before.save(stage01)

            # Iterate equipment stages
            for stage_id, active_items in STAGES[1:]:
                new_piece = active_items[-1]
                print(f"  - {stage_id}: adding {new_piece}")

                mask = create_piece_mask(new_piece)
                mask_path = combo_dir / "_tmp_mask.png"
                mask.save(mask_path)

                prompt = (
                    f"chibi, male {class_name.lower()}, {meta['style']}, wearing {material_desc} "
                    f"{meta.get(new_piece, new_piece)}, coherent style, same pose, same proportions, clean outlines"
                )
                neg = "text, watermark, signature, extra limbs, distorted hands, blurry, logo, artifacts"

                print("[PROMPT:INPAINT]")
                print(f"class={class_name} material={material_name} stage={stage_id} piece={new_piece}")
                print(f"[+] {prompt}")
                print(f"[-] {neg}")
                print(f"[CKPT] {CKPT_NAME}  [LORAS] {LORAS}")
                print(f"[INPAINT] denoise={INPAINT_DENOISE} steps={STEPS} cfg={CFG} sampler={SAMPLER} sched={SCHEDULER}")
                print(f"[MASK] bbox={mask.getbbox()} path={mask_path}")

                seed = deterministic_seed(class_name, material_name, stage_id)
                out_img = queue_and_wait(wf_inpaint(current_base_path, mask_path, prompt, neg, seed))
                if not out_img:
                    print("    Failed stage; skipping material.")
                    break

                # Compose explicitly: previous stage + (masked) inpaint result
                stage_img = combine_inpaint_with_base(stage_before, out_img, mask)

                # Save full stage
                stage_path = stages_dir / f"{stage_id}.png"
                stage_img.save(stage_path)

                # Save isolated piece (cropped) from masked inpaint result
                _, delta_cropped = extract_piece_delta_simple(out_img, mask)
                if delta_cropped is None:
                    print("    Warning: piece delta was empty (mask too small?).")
                else:
                    delta_path = pieces_dir / f"{stage_id}_{new_piece}.png"
                    delta_cropped.save(delta_path)

                # Update base for next stage (true cumulative evolution)
                stage_before = stage_img
                stage_before.save(current_base_path)

            # Finished this material: the last stage becomes the base for the next material tier
            current_base = stage_before
            current_base.save(current_base_path)

    print("\nGeneration complete.")


if __name__ == "__main__":
    main()
