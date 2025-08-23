import io
import json
import re
import time
from pathlib import Path
import requests
from PIL import Image

COMFY = "http://127.0.0.1:8188"
CLIENT_ID = "chibi-evolution"
ROOT = Path(__file__).parent
MD_PATH = ROOT / "evolution_workflow.md"
BASE = (ROOT / "base_body.png").resolve()
MASKS = (ROOT / "masks").resolve()
OUT_DIR = ROOT / "out" / "Warrior" / "Leather" / "stages"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# helper: pick an available checkpoint
CKPT_DIR = ROOT / "ComfyUI" / "models" / "checkpoints"
PREFERRED = [
    "v1-5-pruned-emaonly.safetensors",
    "AnythingV5.safetensors",
    "cartoonxl_v10.safetensors",
]
CKPT_NAME = None
if CKPT_DIR.exists():
    have = {p.name for p in CKPT_DIR.iterdir() if p.is_file()}
    for name in PREFERRED:
        if name in have:
            CKPT_NAME = name
            break
if CKPT_NAME is None:
    CKPT_NAME = "AnythingV5.safetensors"

# Read JSON workflow from MD (between <![CDATA[ and ]]> )
md = MD_PATH.read_text(encoding="utf-8")
match = re.search(r"<workflow-json><!\[CDATA\[(.*?)\]\]></workflow-json>", md, re.DOTALL)
if not match:
    match = re.search(r"\n\{[\s\S]*?\}\n", md)
assert match, "Workflow JSON block not found in evolution_workflow.md"
wf_str = match.group(1) if match.lastindex else match.group(0)

# Strip comments
wf_str = re.sub(r"/\*[\s\S]*?\*/", "", wf_str)
wf_str = re.sub(r"(^|\s)//.*$", "", wf_str, flags=re.MULTILINE)

# Replace placeholders
positive_common = (
    "2D chibi RPG fantasy, mobile game asset, colorful cartoon, clean smooth outlines, soft shading, "
    "single character, full body, front view, neutral idle pose, consistent proportions"
)
repl = {
    "stage_pos_boots": f"{positive_common}; wearing Leather boots (brown stitched leather, simple, matte).",
    "stage_neg_boots": "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet, no pants, no chest armor/robe, no gloves, no helmet, no weapon",
    "stage_pos_pants": f"{positive_common}; wearing Leather boots and Leather pants/greaves (brown stitched leather, simple, matte).",
    "stage_neg_pants": "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet, no chest armor/robe, no gloves, no helmet, no weapon",
    "stage_pos_chest": f"{positive_common}; wearing Leather boots, pants and Leather body armor (brown stitched leather, simple, matte).",
    "stage_neg_chest": "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet, no gloves, no helmet, no weapon",
    "stage_pos_gloves": f"{positive_common}; wearing full set with Leather gloves/gauntlets (brown stitched leather, simple, matte).",
    "stage_neg_gloves": "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet, no helmet, no weapon",
    "stage_pos_helmet": f"{positive_common}; full set with Leather helmet (brown stitched leather, simple, matte).",
    "stage_neg_helmet": "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet, no weapon",
    "stage_pos_weapon": f"{positive_common}; full set with Leather sword (brown stitched leather, simple, matte).",
    "stage_neg_weapon": "worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet",
    "SEED_BOOTS": 111, "SEED_PANTS": 222, "SEED_CHEST": 333, "SEED_GLOVES": 444, "SEED_HELMET": 555, "SEED_WEAPON": 666,
}
for k, v in repl.items():
    wf_str = wf_str.replace(f"{{{{{k}}}}}", str(v))

wf = json.loads(wf_str)

# Force checkpoint
if "ckpt" in wf.get("prompt", {}):
    wf["prompt"]["ckpt"]["inputs"]["ckpt_name"] = CKPT_NAME

prompt = wf["prompt"]

# Fix absolute paths for images (LoadImage nodes)
for key, node in list(prompt.items()):
    if isinstance(node, dict) and node.get("class_type") == "LoadImage":
        img_rel = node["inputs"]["image"]
        p = BASE if "base_body" in img_rel else MASKS / Path(img_rel).name
        prompt[key]["inputs"]["image"] = str(p)

# Insert ImageToMask nodes and rewire masks for VAEEncodeForInpaint
mask_map = {
    "m_boots": "mask_boots",
    "m_pants": "mask_pants",
    "m_chest": "mask_chest",
    "m_gloves": "mask_gloves",
    "m_helmet": "mask_helmet",
    "m_weapon": "mask_weapon",
}
for load_node, mask_node in mask_map.items():
    if load_node in prompt:
        prompt[mask_node] = {
            "class_type": "ImageToMask",
            "inputs": {"image": [load_node, 0], "channel": "alpha"}
        }

# rewire each enc_* mask input to the ImageToMask output
for name, node in list(prompt.items()):
    if isinstance(node, dict) and node.get("class_type") == "VAEEncodeForInpaint":
        mask_link = node["inputs"].get("mask")
        if isinstance(mask_link, list) and len(mask_link) == 2:
            src = mask_link[0]
            if src in mask_map:
                prompt[name]["inputs"]["mask"] = [mask_map[src], 0]
        # ensure grow_mask_by exists
        prompt[name]["inputs"].setdefault("grow_mask_by", 4)

# Post to /prompt and wait
r = requests.post(f"{COMFY}/prompt", json={"prompt": prompt, "client_id": CLIENT_ID}); r.raise_for_status()
prompt_id = r.json()["prompt_id"]

while True:
    h = requests.get(f"{COMFY}/history/{prompt_id}").json()
    if prompt_id in h and h[prompt_id].get("outputs"):
        outs = h[prompt_id]["outputs"]
        for node_name, node_out in outs.items():
            if "images" in node_out:
                meta = node_out["images"][0]
                img_b = requests.get(f"{COMFY}/view", params=meta).content
                im = Image.open(io.BytesIO(img_b)).convert("RGBA")
                fname = node_name.replace("save_", "stage_") + ".png"
                im.save(OUT_DIR / fname)
        print(f"Saved stages to {OUT_DIR}")
        break
    time.sleep(1)
