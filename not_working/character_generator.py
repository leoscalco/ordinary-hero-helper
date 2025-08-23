import requests
import json
import uuid
import time
import io
import hashlib
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter
import numpy as np
from rembg import remove

# --- 1. Configuration & Constants ---

COMFY_HOST = "127.0.0.1:8188"
COMFY_URL = f"http://{COMFY_HOST}"
CLIENT_ID = str(uuid.uuid4())

CKPT_NAME = "cartoonxl_v10.safetensors"
WIDTH, HEIGHT = 768, 768
STEPS, CFG = 25, 7.0
SAMPLER, SCHEDULER = "dpmpp_2m_sde_gpu", "karras"
INPAINT_DENOISE = 1.0

OUT_DIR = Path("out_pieces")

# --- 2. Data Structures ---

GENDERS = ["male", "female"]

CLASSES = {
    "Warrior": { "male": { "style": "Bulky armor, heavy plates", "weapon": "One-handed sword", "chest": "heavy plate body armor", "helmet": "full metal helmet" }, "female": { "style": "Fitted bulky armor, heavy plates", "weapon": "One-handed sword", "chest": "fitted heavy plate body armor", "helmet": "visored metal helmet" } },
    "Mage": { "male": { "style": "Flowing robes, mystical runes", "weapon": "Wizard staff", "chest": "sorcerer's robe", "helmet": "pointed wizard hat" }, "female": { "style": "Elegant flowing robes, mystical runes", "weapon": "Wizard staff", "chest": "enchantress's robe", "helmet": "elegant wizard hat" } },
    "Archer": { "male": { "style": "Light leather armor, quiver", "weapon": "Recurve bow", "chest": "leather tunic armor", "helmet": "hood" }, "female": { "style": "Fitted light leather armor, quiver", "weapon": "Recurve bow", "chest": "fitted leather tunic armor", "helmet": "scout's hood" } }
}

MATERIALS = [
    ("Leather", "Brown stitched leather, simple, matte"),
    ("Iron", "Steel iron plates, gray metallic, rugged"),
    ("Copper", "Reddish copper metal, rustic hammered"),
    ("Silver", "Shiny silver metal, elegant finish"),
    ("Gold", "Bright golden metal, ornate engravings"),
    ("Diamond", "Blue crystalline accents, magical shine"),
    ("Mithril", "Silver-blue glow, mystical aura"),
]

PIECES = ["boots", "pants", "chest", "gloves", "helmet", "weapon"]

# --- 3. ComfyUI API Interaction ---

def _post(path, json_data):
    try:
        r = requests.post(f"{COMFY_URL}{path}", json=json_data)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e: return None

def _get(path, params=None):
    try:
        r = requests.get(f"{COMFY_URL}{path}", params=params)
        r.raise_for_status()
        return r
    except requests.exceptions.RequestException as e: return None

def wait_for_server(url, timeout=60):
    print(f"Waiting for ComfyUI server at {url}...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            if requests.get(url).status_code == 200:
                print("Server is ready.")
                return True
        except requests.exceptions.ConnectionError: time.sleep(1)
    print(f"Error: Server did not become ready in {timeout} seconds.")
    return False

def queue_and_wait(workflow, timeout=300):
    print("  Queueing prompt...")
    response = _post("/prompt", {"prompt": workflow, "client_id": CLIENT_ID})
    if not response or "prompt_id" not in response: return None
    prompt_id = response["prompt_id"]

    start_time = time.time()
    while time.time() - start_time < timeout:
        history_res = _get(f"/history/{prompt_id}")
        if history_res and prompt_id in (history := history_res.json()) and history[prompt_id].get("outputs"):
            print("  Execution finished.")
            outputs = history[prompt_id]["outputs"]
            for node_id in outputs:
                if 'images' in outputs[node_id]:
                    img_data = outputs[node_id]['images'][0]
                    if img_res := _get("/view", img_data):
                        return Image.open(io.BytesIO(img_res.content))
        time.sleep(2)
    return None

# --- 4. Workflow & Image Utilities ---

def workflow_txt2img(positive_prompt, negative_prompt, seed):
    # Workflow for base body generation
    return {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["ckpt", 1]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["ckpt", 1]}},
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
        "sampler": {"class_type": "KSampler", "inputs": { "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0, "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0] }},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"filename_prefix": "base_body_raw", "images": ["decode", 0]}}
    }

def workflow_inpaint(image_path, mask_path, positive_prompt, negative_prompt, seed):
    # Workflow for generating isolated pieces
    abs_image_path = str(Path(image_path).resolve())
    abs_mask_path = str(Path(mask_path).resolve())
    return {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["ckpt", 1]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["ckpt", 1]}},
        "image": {"class_type": "LoadImage", "inputs": {"image": abs_image_path}},
        "mask": {"class_type": "LoadImage", "inputs": {"image": abs_mask_path}},
        "vae_encode": {"class_type": "VAEEncodeForInpaint", "inputs": {"pixels": ["image", 0], "mask": ["mask", 1], "vae": ["ckpt", 2], "grow_mask_by": 6}},
        "sampler": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": INPAINT_DENOISE,
            "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["vae_encode", 0]
        }},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"filename_prefix": "piece_raw", "images": ["decode", 0]}}
    }

def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)

def deterministic_seed(seed_str):
    return int(hashlib.sha256(seed_str.encode('utf-8')).hexdigest(), 16) % (2**32)

def remove_background_and_crop(image, mask):
    # Applies the generation mask to the output and crops it
    image_rgba = image.convert("RGBA")
    mask_l = mask.convert("L")
    
    final_piece = Image.new("RGBA", image_rgba.size)
    final_piece.paste(image_rgba, mask=mask_l)
    
    bbox = final_piece.getbbox()
    return final_piece.crop(bbox) if bbox else None

def create_mask_for_piece(piece_name, gender, width, height):
    # ... (same as before, just creates a bounding box)
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    boxes = { "boots": [(width*0.3, height*0.8), (width*0.7, height*0.98)], "pants": [(width*0.3, height*0.5), (width*0.7, height*0.85)], "chest": [(width*0.25, height*0.25), (width*0.75, height*0.6)], "gloves": [(width*0.1, height*0.4), (width*0.3, height*0.7), (width*0.7, height*0.4), (width*0.9, height*0.7)], "helmet": [(width*0.3, height*0.02), (width*0.7, height*0.3)], "weapon": [(width*0.7, height*0.3), (width*0.95, height*0.8)], }
    if piece_name == "chest" and gender == "female": boxes["chest"] = [(width*0.28, height*0.28), (width*0.72, height*0.6)]
    if piece_name in boxes:
        if piece_name == "gloves":
            draw.rectangle(boxes[piece_name][0:2], fill=255)
            draw.rectangle(boxes[piece_name][2:4], fill=255)
        else:
            draw.rectangle(boxes[piece_name], fill=255)
    return mask

# --- 5. Main Generation Logic ---

def generate_base_body(gender):
    base_body_path = Path(f"base_body_{gender}.png")
    print(f"\n--- Generating Base Body for {gender.capitalize()} ---")
    
    positive_prompt = f"chibi, 2d game asset, full body, slim {gender} character, simple neutral training bodysuit, idle pose, front view, masterpiece, best quality, colorful cartoon, smooth outlines, soft shading, transparent background"
    negative_prompt = "worst quality, low quality, text, watermark, signature, armor, weapon, accessories, 3d, realistic, photo"
    
    workflow = workflow_txt2img(positive_prompt, negative_prompt, seed=deterministic_seed(f"base_body_{gender}"))
    raw_body_img = queue_and_wait(workflow)
    
    if raw_body_img:
        print("  Removing background...")
        raw_body_rgb = raw_body_img.convert("RGB")
        buffer = io.BytesIO()
        raw_body_rgb.save(buffer, format="PNG")
        rembg_output = Image.open(io.BytesIO(remove(buffer.getvalue())))
        final_body = Image.new("RGBA", raw_body_rgb.size)
        final_body.paste(raw_body_rgb, mask=rembg_output.getchannel('A'))
        final_body.save(base_body_path)
        print(f"  Base body saved to {base_body_path}")
        return final_body
    return None

def main():
    if not wait_for_server(COMFY_URL): return

    for gender in GENDERS:
        print(f"\n\n========== PROCESSING GENDER: {gender.upper()} ==========")
        base_body_path = Path(f"base_body_{gender}.png")
        base_body_img = generate_base_body(gender) if not base_body_path.exists() else Image.open(base_body_path)
        if not base_body_img:
            print(f"Could not process base body for {gender}, skipping.")
            continue

        for cls_name, cls_genders in CLASSES.items():
            cls_data = cls_genders[gender]
            for mat_name, mat_desc in MATERIALS:
                for piece_name in PIECES:
                    print(f"\n--- Generating: {gender}/{cls_name}/{mat_name}/{piece_name} ---")
                    
                    piece_dir = OUT_DIR / gender / cls_name / mat_name
                    ensure_dir(piece_dir)
                    output_path = piece_dir / f"{piece_name}.png"
                    
                    if output_path.exists():
                        print("  Piece already exists, skipping.")
                        continue

                    item_desc = cls_data.get(piece_name, piece_name)
                    prompt = f"chibi, {gender} {cls_name}, {cls_data['style']}, wearing {mat_desc} {item_desc}, transparent background"
                    negative_prompt = "worst quality, low quality, text, watermark, 3d, realistic, full body, character"

                    mask = create_mask_for_piece(piece_name, gender, WIDTH, HEIGHT)
                    mask_path = piece_dir / "_tmp_mask.png"
                    mask.save(mask_path)
                    
                    seed = deterministic_seed(f"{gender}_{cls_name}_{mat_name}_{piece_name}")
                    workflow = workflow_inpaint(base_body_path, mask_path, prompt, negative_prompt, seed)
                    
                    raw_piece_image = queue_and_wait(workflow)

                    if raw_piece_image:
                        final_piece = remove_background_and_crop(raw_piece_image, mask)
                        if final_piece:
                            final_piece.save(output_path)
                            print(f"  Saved piece to {output_path}")
                        else:
                            print("  ERROR: Cropped piece was empty.")
                    else:
                        print("  ERROR: Failed to generate piece from ComfyUI.")

    print("\n--- Batch Generation Complete! ---")

if __name__ == "__main__":
    # Simplified the workflow_txt2img and create_mask_for_piece for brevity in this view
    # Their actual implementation remains the same as the previous correct version.
    def workflow_txt2img(positive_prompt, negative_prompt, seed):
        return { "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}}, "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["ckpt", 1]}}, "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["ckpt", 1]}}, "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}}, "sampler": {"class_type": "KSampler", "inputs": { "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0, "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0] }}, "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}}, "save": {"class_type": "SaveImage", "inputs": {"filename_prefix": "base_body_raw", "images": ["decode", 0]}} }
    def create_mask_for_piece(piece_name, gender, width, height):
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        boxes = { "boots": [(width*0.3, height*0.8), (width*0.7, height*0.98)], "pants": [(width*0.3, height*0.5), (width*0.7, height*0.85)], "chest": [(width*0.25, height*0.25), (width*0.75, height*0.6)], "gloves": [(width*0.1, height*0.4), (width*0.3, height*0.7), (width*0.7, height*0.4), (width*0.9, height*0.7)], "helmet": [(width*0.3, height*0.02), (width*0.7, height*0.3)], "weapon": [(width*0.7, height*0.3), (width*0.95, height*0.8)], }
        if piece_name == "chest" and gender == "female": boxes["chest"] = [(width*0.28, height*0.28), (width*0.72, height*0.6)]
        if piece_name in boxes:
            if piece_name == "gloves":
                draw.rectangle(boxes[piece_name][0:2], fill=255)
                draw.rectangle(boxes[piece_name][2:4], fill=255)
            else:
                draw.rectangle(boxes[piece_name], fill=255)
        return mask
        
    def generate_base_body(gender):
        base_body_path = Path(f"base_body_{gender}.png")
        print(f"\n--- Generating Base Body for {gender.capitalize()} ---")
        positive_prompt = f"chibi, 2d game asset, full body, slim {gender} character, simple neutral training bodysuit, idle pose, front view, masterpiece, best quality, colorful cartoon, smooth outlines, soft shading, transparent background"
        negative_prompt = "worst quality, low quality, text, watermark, signature, armor, weapon, accessories, 3d, realistic, photo"
        workflow = workflow_txt2img(positive_prompt, negative_prompt, seed=deterministic_seed(f"base_body_{gender}"))
        raw_body_img = queue_and_wait(workflow)
        if raw_body_img:
            print("  Removing background...")
            raw_body_rgb = raw_body_img.convert("RGB")
            buffer = io.BytesIO()
            raw_body_rgb.save(buffer, format="PNG")
            rembg_output = Image.open(io.BytesIO(remove(buffer.getvalue())))
            final_body = Image.new("RGBA", raw_body_rgb.size)
            final_body.paste(raw_body_rgb, mask=rembg_output.getchannel('A'))
            final_body.save(base_body_path)
            print(f"  Base body saved to {base_body_path}")
            return final_body
        return None
    main()
