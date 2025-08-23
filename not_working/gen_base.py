import io
import time
import uuid
from pathlib import Path
import requests
from PIL import Image
from rembg import remove

COMFY = "http://127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())
ROOT = Path(__file__).parent
OUT = ROOT / "base_body.png"

# pick an available checkpoint
CKPT_DIR = ROOT / "ComfyUI" / "models" / "checkpoints"
PREFERRED = [
    "v1-5-pruned-emaonly.safetensors",
    "AnythingV5.safetensors",
    "cartoonxl_v10.safetensors",
]
ckpt = None
if CKPT_DIR.exists():
    have = {p.name for p in CKPT_DIR.iterdir() if p.is_file()}
    for name in PREFERRED:
        if name in have:
            ckpt = name
            break
if ckpt is None:
    ckpt = "AnythingV5.safetensors"

pos = (
  "2D chibi RPG fantasy, mobile game asset, colorful cartoon, smooth clean outlines, soft shading, "
  "single character, full body, front view, neutral idle pose, consistent proportions, training outfit"
)
neg = "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet"

WIDTH = HEIGHT = 768

workflow = {
  "prompt": {
    "ckpt": {"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name": ckpt}},
    "pos": {"class_type":"CLIPTextEncode","inputs":{"text": pos, "clip":["ckpt",1]}},
    "neg": {"class_type":"CLIPTextEncode","inputs":{"text": neg, "clip":["ckpt",1]}},
    "lat": {"class_type":"EmptyLatentImage","inputs":{"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
    "ks" : {"class_type":"KSampler","inputs":{
      "seed": 123456, "steps": 26, "cfg": 6.5, "sampler_name":"dpmpp_2m", "scheduler":"karras", "denoise":1.0,
      "model":["ckpt",0], "positive":["pos",0], "negative":["neg",0], "latent_image":["lat",0]
    }},
    "dec": {"class_type":"VAEDecode","inputs":{"samples":["ks",0], "vae":["ckpt",2]}},
    "save": {"class_type":"SaveImage","inputs":{"images":["dec",0], "filename_prefix":"_tmp_base"}}
  }
}

r = requests.post(f"{COMFY}/prompt", json={"prompt": workflow["prompt"], "client_id": CLIENT_ID}); r.raise_for_status()
prompt_id = r.json()["prompt_id"]

while True:
    h = requests.get(f"{COMFY}/history/{prompt_id}").json()
    if prompt_id in h and h[prompt_id].get("outputs"):
        outs = h[prompt_id]["outputs"]
        for node in outs.values():
            if "images" in node:
                meta = node["images"][0]
                img_b = requests.get(f"{COMFY}/view", params=meta).content
                base = Image.open(io.BytesIO(img_b)).convert("RGB")
                # remove background
                buf = io.BytesIO(); base.save(buf, format="PNG")
                alpha = Image.open(io.BytesIO(remove(buf.getvalue())))
                rgba = Image.new("RGBA", base.size)
                rgba.paste(base, mask=alpha.getchannel("A"))
                rgba.save(OUT)
                print(f"Saved {OUT}")
                raise SystemExit(0)
    time.sleep(1)
