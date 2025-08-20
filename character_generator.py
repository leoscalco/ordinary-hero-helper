import requests
import json
import uuid
import time
import os
import io
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw
import numpy as np
from rembg import remove

# --- 1. Configuration & Constants ---

# ComfyUI server details
COMFY_HOST = "127.0.0.1:8188"
COMFY_URL = f"http://{COMFY_HOST}"
CLIENT_ID = str(uuid.uuid4())

# Generation parameters
CKPT_NAME = "v1-5-pruned-emaonly-fp16.safetensors"  # IMPORTANT: Change to your preferred chibi/anime model
WIDTH, HEIGHT = 768, 768
STEPS, CFG = 25, 7.0
SAMPLER, SCHEDULER = "dpmpp_2m_sde_gpu", "karras"
INPAINT_DENOISE = 0.85

# Output directory
OUT_DIR = Path("character_output")

# --- 2. ComfyUI API Interaction ---

def _post(path, json_data):
    """Helper to send a POST request to the ComfyUI server."""
    try:
        response = requests.post(f"{COMFY_URL}{path}", json=json_data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error communicating with ComfyUI: {e}")
        return None

def _get(path, params=None):
    """Helper to send a GET request to the ComfyUI server."""
    try:
        response = requests.get(f"{COMFY_URL}{path}", params=params)
        response.raise_for_status()
        return response
    except requests.exceptions.RequestException as e:
        print(f"Error communicating with ComfyUI: {e}")
        return None

def wait_for_server(url, timeout=60):
    """Waits for the ComfyUI server to be ready."""
    print(f"Waiting for ComfyUI server at {url}...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(url)
            if response.status_code == 200:
                print("Server is ready.")
                return True
        except requests.exceptions.ConnectionError:
            time.sleep(1)
    print(f"Error: Server did not become ready in {timeout} seconds.")
    return False

def queue_and_wait(workflow, timeout=300):
    """Queues a workflow and waits for the execution to finish, returning the final image."""
    print("Queueing prompt...")
    if not workflow:
        return None
    
    data = {"prompt": workflow["prompt"], "client_id": CLIENT_ID}
    response = _post("/prompt", data)
    if not response or "prompt_id" not in response:
        print("Error: Failed to queue prompt.")
        return None
        
    prompt_id = response["prompt_id"]
    print(f"Prompt queued with ID: {prompt_id}")

    start_time = time.time()
    while time.time() - start_time < timeout:
        history_response = _get(f"/history/{prompt_id}")
        if not history_response:
            time.sleep(2)
            continue

        history = history_response.json()
        if prompt_id in history and history[prompt_id].get("outputs"):
            print("Execution finished.")
            outputs = history[prompt_id]["outputs"]
            # Find the final SaveImage output
            for node_id in outputs:
                node_output = outputs[node_id]
                if 'images' in node_output:
                    image_data = node_output['images'][0]
                    image_response = _get("/view", image_data)
                    if image_response:
                        return Image.open(io.BytesIO(image_response.content))
            print("Error: Could not find image output in history.")
            return None
        time.sleep(2)

    print(f"Error: Workflow did not complete in {timeout} seconds.")
    return None

# --- 3. Workflow Definitions ---

def workflow_txt2img(positive_prompt, negative_prompt, seed):
    """Creates a ComfyUI workflow for text-to-image generation."""
    return {
        "prompt": {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["ckpt", 1]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["ckpt", 1]}},
            "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
            "sampler": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0,
                "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0]
            }},
            "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"filename_prefix": "base_body_raw", "images": ["decode", 0]}}
        }
    }

def workflow_inpaint(image_path, mask_path, positive_prompt, negative_prompt, seed):
    """Creates a ComfyUI workflow for cumulative inpainting."""
    
    # Resolve to absolute paths so ComfyUI can find the files
    abs_image_path = str(Path(image_path).resolve())
    abs_mask_path = str(Path(mask_path).resolve())

    return {
        "prompt": {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["ckpt", 1]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["ckpt", 1]}},
            "image": {"class_type": "LoadImage", "inputs": {"image": abs_image_path}},
            "mask": {"class_type": "LoadImage", "inputs": {"image": abs_mask_path}},
            "inpaint_preprocess": {"class_type": "InpaintPreprocessor", "inputs": {"image": ["image", 0], "mask": ["mask", 1]}},
            "vae_encode": {"class_type": "VAEEncode", "inputs": {"pixels": ["inpaint_preprocess", 0], "vae": ["ckpt", 2]}},
            "noise_mask": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["vae_encode", 0], "mask": ["mask", 1]}},
            "sampler": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": INPAINT_DENOISE,
                "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["noise_mask", 0]
            }},
            "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"filename_prefix": "inpaint_stage", "images": ["decode", 0]}}
        }
    }

# --- 4. Image & Mask Utilities ---

def ensure_dir(path):
    """Ensures a directory exists."""
    path.mkdir(parents=True, exist_ok=True)

def extract_delta_piece(img_before, img_after, feather=5, thr=30):
    """Isolates the newly added piece by comparing before and after images."""
    diff = ImageChops.difference(img_after.convert('RGB'), img_before.convert('RGB'))
    diff_arr = np.array(diff)
    mask_arr = np.any(diff_arr > thr, axis=2).astype(np.uint8) * 255
    mask = Image.fromarray(mask_arr, 'L')
    
    if not mask.getbbox():
        return None

    piece = Image.new("RGBA", img_after.size)
    piece.paste(img_after, mask=mask)
    
    # Feather the mask slightly for cleaner edges
    if feather > 0:
        # Convert the mask to the correct mode ('L') before applying the filter
        feathered_mask = Image.fromarray(np.array(mask)).convert('L').filter(ImageFilter.GaussianBlur(feather))
        piece.putalpha(feathered_mask)

    return piece.crop(piece.getbbox())

def create_mask_for_item(item_name, width, height):
    """
    Creates a placeholder mask for a given item.
    NOTE: This is a very simple implementation using bounding boxes.
    For better results, you might want to create these masks manually
    or use a more sophisticated detection method.
    """
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    
    # Approximate bounding boxes for a centered character
    boxes = {
        "boots": [(width*0.3, height*0.8), (width*0.7, height*0.98)],
        "pants": [(width*0.3, height*0.5), (width*0.7, height*0.85)],
        "gloves": [(width*0.1, height*0.4), (width*0.3, height*0.7), (width*0.7, height*0.4), (width*0.9, height*0.7)],
        "body_armor": [(width*0.25, height*0.25), (width*0.75, height*0.6)],
        "helmet": [(width*0.3, height*0.02), (width*0.7, height*0.3)],
        "weapon": [(width*0.7, height*0.3), (width*0.95, height*0.8)], # Assumes right hand
    }
    
    if item_name in boxes:
        if item_name == "gloves":
             draw.rectangle(boxes[item_name][0:2], fill=255)
             draw.rectangle(boxes[item_name][2:4], fill=255)
        else:
            draw.rectangle(boxes[item_name], fill=255)
    else:
        print(f"Warning: No mask definition for item '{item_name}'. Creating empty mask.")

    return mask

# --- 5. Main Execution Logic ---

def main():
    """Main function to generate the character assets."""
    if not wait_for_server(COMFY_URL):
        return

    ensure_dir(OUT_DIR)
    
    # --- Part 1: Generate Base Body ---
    print("\n--- Generating Base Body ---")
    base_body_path = OUT_DIR / "base_body.png"
    
    positive_prompt = "chibi, 2d game asset, full body, athletic male character, powerful heroic stance, confident expression, simple neutral training bodysuit, front view, masterpiece, best quality, colorful cartoon, smooth outlines, soft shading"
    negative_prompt = "worst quality, low quality, normal quality, text, watermark, signature, armor, weapon, accessories, holding anything, 3d, realistic, photo, slim, weak"
    
    workflow = workflow_txt2img(positive_prompt, negative_prompt, seed=np.random.randint(0, 2**32-1))
    
    raw_body_img = queue_and_wait(workflow)
    
    if raw_body_img:
        print("Removing background from base body...")
        # rembg expects bytes, so we save to an in-memory buffer
        buffer = io.BytesIO()
        raw_body_img.save(buffer, format="PNG")
        buffer.seek(0)
        
        body_no_bg_bytes = remove(buffer.read())
        
        final_body = Image.open(io.BytesIO(body_no_bg_bytes))
        final_body.save(base_body_path)
        print(f"Base body saved to {base_body_path}")
    else:
        print("Error: Failed to generate base body. Exiting.")
        return

    # --- Part 2: Cumulative Inpainting ---
    print("\n--- Starting Cumulative Inpainting ---")

    # Define items and prompts for each stage
    stages = [
        {"item": "boots", "prompt": "wearing simple leather boots"},
        {"item": "pants", "prompt": "wearing sturdy leather pants"},
        {"item": "gloves", "prompt": "wearing matching leather gloves"},
        {"item": "body_armor", "prompt": "wearing ornate steel body armor"},
        {"item": "helmet", "prompt": "wearing a full steel helmet"},
        {"item": "weapon", "prompt": "holding a large steel sword in right hand"},
    ]
    
    current_image = final_body
    current_image_path = base_body_path

    for i, stage in enumerate(stages):
        item = stage["item"]
        item_prompt = stage["prompt"]
        stage_num = i + 2 # Starts from 02
        
        print(f"\n--- Stage {stage_num}: Adding {item} ---")
        
        stage_dir = OUT_DIR / f"{stage_num:02d}_{item}"
        ensure_dir(stage_dir)
        
        # 1. Create and save the mask for the current item
        mask_image = create_mask_for_item(item, WIDTH, HEIGHT)
        mask_path = stage_dir / f"_mask.png"
        mask_image.save(mask_path)
        print(f"Saved mask to {mask_path}")

        # 2. Define full prompt for this stage
        full_positive_prompt = f"{positive_prompt}, {item_prompt}"

        # 3. Build and queue the inpainting workflow
        workflow = workflow_inpaint(
            current_image_path,
            mask_path,
            full_positive_prompt,
            negative_prompt,
            seed=np.random.randint(0, 2**32-1)
        )
        
        new_stage_image = queue_and_wait(workflow)
        
        if new_stage_image:
            # 4. Save the full updated character (stage image)
            new_stage_path = stage_dir / f"stage_{item}.png"
            new_stage_image.save(new_stage_path)
            print(f"Saved stage image to {new_stage_path}")

            # 5. Calculate and save the isolated piece (delta image)
            delta_piece = extract_delta_piece(current_image, new_stage_image)
            if delta_piece:
                piece_path = stage_dir / f"piece_{item}.png"
                delta_piece.save(piece_path)
                print(f"Saved isolated piece to {piece_path}")
            else:
                print("Could not detect a change to extract piece.")
                
            # 6. Update references for the next loop
            current_image = new_stage_image
            current_image_path = new_stage_path
        else:
            print(f"Error: Failed to complete stage for {item}. Stopping process.")
            break

    print("\n--- Character Generation Complete! ---")

if __name__ == "__main__":
    # Add an import check for Pillow, which is used for image processing
    try:
        from PIL import Image, ImageChops, ImageDraw, ImageFilter
    except ImportError:
        print("Pillow is not installed. Please install it with 'pip install Pillow'")
        exit()
    main()
