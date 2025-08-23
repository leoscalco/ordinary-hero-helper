# -*- coding: utf-8 -*-
"""
Pipeline acumulativo para ComfyUI:
1) Gera BASE BODY (txt2img) se não existir (fundo removido -> PNG RGBA).
2) Faz INPAINT por estágios, sempre partindo da imagem do estágio anterior.
3) Salva estágio completo e a peça isolada (delta vs. estágio anterior).

Saída:
out_inpaint/
  <Classe>/<Material>/stages/01_underpants.png ... 07_weapon.png
  <Classe>/<Material>/pieces/02_boots_boots.png ... 07_weapon_weapon.png
  _raw/  (auditoria)

Atenção: O "base body" usa um traje neutro (bodysuit/shorts) para manter segurança,
servindo como base para sobrepor as peças.
"""

import os, io, time, json, hashlib, requests
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm
from rembg import remove as rembg_remove

# ------------------------------
# CONFIGURAÇÕES GERAIS / COMFYUI
# ------------------------------
COMFY = "http://127.0.0.1:8188"

CKPT_NAME  = "cartoonxl_v10.safetensors"  # troque para seu modelo (ex.: "anything-v4.5.safetensors" ou similar chibi)
WIDTH = HEIGHT = 768
STEPS = 24
CFG = 6.0
SAMPLER = "dpmpp_2m"
SCHEDULER = "karras"

# Denoise < 1.0 garante que só a área mascarada mude
DENOISE = 0.55

OUT_DIR = Path("./out_inpaint")
RAW_DIR = OUT_DIR / "_raw"

# Caminho do arquivo base; se não existir, o script gerará automaticamente.
BASE_BODY_IMAGE = "./base_body.png"

# ------------------------------
# CLASSES / MATERIAIS / ESTÁGIOS
# ------------------------------
CLASSES = {
    "Warrior": {"style": "bulky armor when equipped, heavy plates, heroic silhouette", "weapon": "one-handed sword"},
    "Mage":    {"style": "flowing robes, mystical runes, arcane motifs",                "weapon": "wizard staff"},
    "Archer":  {"style": "light armor when equipped, cloak optional, quiver, agile",    "weapon": "recurve bow"},
}

MATERIALS = [
    ("Leather", "brown stitched leather, simple, matte"),
    ("Iron",    "steel iron plates, gray metallic, rugged"),
    ("Copper",  "reddish copper metal, rustic hammered"),
    ("Silver",  "shiny silver metal, elegant finish"),
    ("Gold",    "bright gold metal, ornate engravings"),
    ("Diamond", "blue crystalline accents, magical shine"),
    ("Mithril", "silver-blue glow, lightweight mystical aura"),
]

# Ordem incremental (sete níveis)
STAGES = [
    ("01_underpants", []),
    ("02_boots",   ["boots"]),
    ("03_pants",   ["boots","pants"]),
    ("04_gloves",  ["boots","pants","gloves"]),
    ("05_body",    ["boots","pants","gloves","body"]),
    ("06_helmet",  ["boots","pants","gloves","body","helmet"]),
    ("07_weapon",  ["boots","pants","gloves","body","helmet","weapon"]),
]

# ------------------------------
# PROMPTS (BASE BODY + ESTÁGIOS)
# ------------------------------
# Base body (seguro): traje neutro (bodysuit/shorts)
BASE_BODY_POS = (
    "2D chibi RPG fantasy style character, male, slim stylized proportions, "
    "front view, idle neutral pose, full body centered, colorful cartoon, "
    "clean smooth outlines, soft shading, mobile game asset, "
    "wearing a plain, tight, neutral training bodysuit or shorts-only outfit, "
    "no armor, no weapon, no accessories, simple and modest outfit"
)
BASE_BODY_NEG = (
    "nsfw, nipples, gore, multiple characters, collage, spritesheet, armor, boots, pants, gloves, "
    "helmet, weapon, accessories, cloak, cape, text, watermark, logo, background, scenery, "
    "realistic, photorealistic"
)

# Estágios (peças)
BASE_STYLE = (
    "2D chibi RPG fantasy, mobile game asset, colorful, cartoon, detailed, "
    "smooth clean outlines, soft shading, SINGLE character, full body, front view, "
    "male, slim stylized proportions, neutral idle pose, centered, vector-like finish"
)
NEGATIVE_BASE = (
    "nsfw, nipples, gore, deformed, extra limbs, bad anatomy, lowres, blurry, "
    "multiple characters, collage, grid, spritesheet, UV map, texture sheet, pattern, "
    "background, scenery, floor, shadow, text, watermark, logo, photorealistic"
)

def pos_prompt(cls, mat, mdesc, active):
    cls_style = CLASSES[cls]["style"]
    parts = ["wearing a plain neutral training bodysuit or shorts-only outfit"]
    if "boots" in active:  parts.append(f"{mat.lower()} boots ({mdesc})")
    if "pants" in active:  parts.append(f"{mat.lower()} pants or greaves ({mdesc})")
    if "gloves" in active: parts.append(f"{mat.lower()} gloves or gauntlets ({mdesc})")
    if "body" in active:
        parts.append(f"{mat.lower()} robe ({mdesc})" if cls=="Mage" else f"{mat.lower()} body armor ({mdesc})")
    if "helmet" in active:
        parts.append(f"{mat.lower()} wizard hat ({mdesc})" if cls=="Mage" else f"{mat.lower()} helmet ({mdesc})")
    if "weapon" in active:
        parts.append(f"{mat.lower()} {CLASSES[cls]['weapon']} ({mdesc})")
    return f"{BASE_STYLE}; {cls_style}; " + "; ".join(parts) + "; single subject, no scene"

def neg_prompt(active):
    all_items = {"boots","pants","gloves","body","helmet","weapon"}
    forbid = ", ".join([f"no {x}" for x in sorted(all_items - set(active))]) if active else \
             "no boots, no pants, no gloves, no body, no helmet, no weapon"
    return f"{NEGATIVE_BASE}, {forbid}, cape, shield, backpack, extra accessories"

# ------------------------------
# COMFYUI HELPERS
# ------------------------------
def _post(path, payload):
    r = requests.post(f"{COMFY}{path}", json=payload)
    r.raise_for_status()
    return r.json()

def _get(path, params=None):
    r = requests.get(f"{COMFY}{path}", params=params)
    r.raise_for_status()
    return r

def queue_and_wait(workflow, timeout=240):
    pid = _post("/prompt", workflow)["prompt_id"]
    t0 = time.time()
    while True:
        h = _get(f"/history/{pid}").json()
        if pid in h and h[pid].get("status",{}).get("completed"):
            outs = h[pid].get("outputs",{})
            for _, node_out in outs.items():
                for im in node_out.get("images", []):
                    return im["filename"], im.get("subfolder",""), im.get("type","output")
        if time.time()-t0 > timeout:
            raise TimeoutError("ComfyUI timeout")
        time.sleep(0.4)

def download_image(filename, img_type="output", subfolder=""):
    r = _get("/view", params={"filename": filename, "type": img_type, "subfolder": subfolder})
    return Image.open(io.BytesIO(r.content)).convert("RGBA")

# ------------------------------
# WORKFLOWS (TXT2IMG / INPAINT)
# ------------------------------
def wf_txt2img(prompt_text, negative_text, seed):
    return {
        "prompt": {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["ckpt", 1]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_text, "clip": ["ckpt", 1]}},
            "lat": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
            "ks": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0,
                "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["lat", 0]
            }},
            "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "base_body"}}
        },
        "client_id": "rpg-inpaint"
    }

def wf_inpaint(img_path, mask_path, prompt_text, negative_text, seed):
    return {
        "prompt": {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["ckpt", 1]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_text, "clip": ["ckpt", 1]}},
            "img": {"class_type": "LoadImage", "inputs": {"image": img_path}},
            "mask": {"class_type": "LoadImage", "inputs": {"image": mask_path}},
            "inpaint_preprocessor": {"class_type": "InpaintPreprocessor", "inputs": {"image": ["img", 0], "mask": ["mask", 1]}},
            "vae": {"class_type": "VAEEncode", "inputs": {"pixels": ["inpaint_preprocessor", 0], "vae": ["ckpt", 2]}},
            "ks": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": DENOISE,
                "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["vae", 0]
            }},
            "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "inpaint_stage"}}
        },
        "client_id": "rpg-inpaint"
    }

# ------------------------------
# IMAGEM: AUXILIARES
# ------------------------------
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def to_transparent(img: Image.Image) -> Image.Image:
    out = rembg_remove(img.convert("RGBA"))
    if isinstance(out, bytes):
        out = Image.open(io.BytesIO(out)).convert("RGBA")
    return out

def deterministic_seed(*parts) -> int:
    h = hashlib.sha256(("::".join(map(str,parts))).encode()).hexdigest()
    return int(h[:15],16) % (2**31-1)

# máscaras retangulares aproximadas (ajuste conforme seu enquadramento)
MASKS = {
    "boots":  (0.22, 0.68, 0.78, 0.98),
    "pants":  (0.25, 0.45, 0.75, 0.78),
    "gloves": (0.05, 0.35, 0.95, 0.60),
    "body":   (0.25, 0.25, 0.75, 0.55),
    "helmet": (0.28, 0.05, 0.72, 0.28),
    "weapon": (0.70, 0.25, 0.95, 0.80),
}

def make_mask(path: str, item: str, w=WIDTH, h=HEIGHT, feather=12):
    from PIL import Image, ImageDraw, ImageFilter
    l, t, r, b = MASKS[item]
    box = (int(l*w), int(t*h), int(r*w), int(b*h))
    m = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(m)
    draw.rectangle(box, fill=255)
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(radius=feather))
    m.save(path)   # <<— salva em escala de cinza (L)
    return path


def delta_piece(prev_rgba: Image.Image, curr_rgba: Image.Image, thr=12, blur_px=1) -> Image.Image:
    prev = prev_rgba.convert("RGBA"); curr = curr_rgba.convert("RGBA")
    if prev.size != curr.size: curr = curr.resize(prev.size, Image.LANCZOS)
    pa, ca = np.array(prev), np.array(curr)
    diff = np.abs(ca[:,:,:3].astype(np.int16) - pa[:,:,:3].astype(np.int16)).astype(np.uint16)
    dsum = diff.sum(axis=2)
    mask = (dsum > thr).astype(np.uint8)*255
    if blur_px>0:
        mask = Image.fromarray(mask, "L").filter(ImageFilter.GaussianBlur(blur_px))
        mask = np.array(mask)
    out = np.zeros_like(ca); out[:,:,:3] = ca[:,:,:3]; out[:,:,3] = mask
    return Image.fromarray(out, "RGBA")

# ------------------------------
# ETAPA 1: GERAR BASE BODY (se necessário)
# ------------------------------
def generate_base_body():
    seed = deterministic_seed("BASE_BODY", "fixed")
    wf = wf_txt2img(BASE_BODY_POS, BASE_BODY_NEG, seed)
    fname, subf, typ = queue_and_wait(wf)
    raw = download_image(fname, img_type=typ, subfolder=subf)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw.save(RAW_DIR / "base_body_raw.png", "PNG", optimize=True)
    rgba = to_transparent(raw)
    rgba.save(BASE_BODY_IMAGE, "PNG", optimize=True)
    return rgba

# ------------------------------
# LOOP PRINCIPAL
# ------------------------------
def main():
    if not Path(BASE_BODY_IMAGE).exists():
        print("[INFO] BASE_BODY_IMAGE não encontrado. Gerando base body automaticamente...")
        generate_base_body()

    ensure_dir(OUT_DIR); ensure_dir(RAW_DIR)

    base_rgba = Image.open(BASE_BODY_IMAGE).convert("RGBA").resize((WIDTH,HEIGHT), Image.LANCZOS)

    for cls in CLASSES.keys():
        cls_seed = deterministic_seed(cls, "fixed")
        for mat, mdesc in MATERIALS:
            combo_dir = OUT_DIR/cls/mat
            ensure_dir(combo_dir/"stages"); ensure_dir(combo_dir/"pieces")

            # estágio inicial: salvar a base como 01_underpants
            prev_stage = base_rgba.copy()
            prev_path = combo_dir/"stages"/"01_underpants.png"
            prev_stage.save(prev_path, "PNG", optimize=True)

            # iterar do 02 ao 07 com inpainting
            for stage_name, active in STAGES[1:]:
                idx = [i for i,(n,_) in enumerate(STAGES) if n==stage_name][0]
                prev_items = STAGES[idx-1][1]
                new_item = list(set(active)-set(prev_items))[0]

                tmp_img = combo_dir/f"_tmp_prev.png"; prev_stage.save(tmp_img, "PNG", optimize=True)
                tmp_mask = combo_dir/f"_tmp_mask_{new_item}.png"; make_mask(str(tmp_mask), new_item)

                pos = pos_prompt(cls, mat, mdesc, active)
                neg = neg_prompt(active)

                wf = wf_inpaint(str(tmp_img), str(tmp_mask), pos, neg, seed=cls_seed)
                try:
                    fname, subf, typ = queue_and_wait(wf)
                    out_img = download_image(fname, img_type=typ, subfolder=subf)
                except Exception as e:
                    print(f"[ERROR] {cls}-{mat}-{stage_name}: {e}")
                    continue

                # manter transparência
                out_t = to_transparent(out_img)

                # salvar estágio completo
                stage_path = combo_dir/"stages"/f"{stage_name}.png"
                out_t.save(stage_path, "PNG", optimize=True)

                # salvar peça isolada (delta)
                piece_img = delta_piece(prev_stage, out_t, thr=10, blur_px=1)
                (combo_dir/"pieces").mkdir(parents=True, exist_ok=True)
                piece_img.save(combo_dir/"pieces"/f"{stage_name}_{new_item}.png", "PNG", optimize=True)

                # avançar
                prev_stage = out_t

    print(f"Concluído. Saídas em: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
