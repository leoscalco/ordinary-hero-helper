import os
import io
import time
import json
import hashlib
import requests
import numpy as np
from PIL import Image
from tqdm import tqdm
from rembg import remove as rembg_remove

# =========================
# CONFIGURAÇÕES GERAIS
# =========================
COMFY_HOST = "http://127.0.0.1:8188"
CKPT_NAME  = "cartoonxl_v10.safetensors"  # troque para seu modelo (ex.: "anything-v4.5.safetensors" ou similar chibi)
WIDTH, HEIGHT = 768, 768
STEPS = 28
CFG = 6.5
SAMPLER = "dpmpp_2m"       # dpmpp_2m, euler, euler_ancestral, etc.
SCHEDULER = "karras"       # normal, karras, exponential, etc.
NEGATIVE_BASE = (
    "no background, no text, no watermark, low quality, worst quality, deformed, extra limbs, "
    "multiple characters, cropped, out of frame, blurry, jpeg artifacts, 3d render"
)
OUT_DIR = "out_chibi_rpg"
CHANGE_THRESHOLD = 12      # limiar de diferença [0..255]; aumente se estiver capturando ruído
FEATHER = 1                # suavização do contorno (pixels)

# =========================
# DOMÍNIO: CLASSES, ITENS, MATERIAIS, ESTÁGIOS
# =========================
CLASSES = {
    "Warrior": {
        "style": "bulky armor when equipped, heavy plates, heroic silhouette",
        "weapon": "one-handed sword"
    },
    "Mage": {
        "style": "flowing robes, mystical runes, arcane motifs",
        "weapon": "wizard staff"
    },
    "Archer": {
        "style": "light armor when equipped, cloak, quiver, agile silhouette",
        "weapon": "recurve bow"
    },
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

# Ordem incremental solicitada (7 níveis):
# 1) Underpants (base), 2) Boots, 3) Pants, 4) Gloves, 5) Body armor/robe, 6) Helmet/Hat, 7) Weapon
STAGES = [
    ("01_underpants", []),
    ("02_boots", ["boots"]),
    ("03_pants", ["boots", "pants"]),
    ("04_gloves", ["boots", "pants", "gloves"]),
    ("05_body", ["boots", "pants", "gloves", "body"]),
    ("06_helmet", ["boots", "pants", "gloves", "body", "helmet"]),
    ("07_weapon", ["boots", "pants", "gloves", "body", "helmet", "weapon"]),
]

# =========================
# PROMPTS
# =========================
def build_positive_prompt(ch_class: str, material_name: str, material_desc: str, active_items: list[str]) -> str:
    """
    Constrói o prompt positivo para o estágio.
    Mantém base estável (chibi 2D, frente, pose neutra), adiciona estilo da classe e itens ativos.
    """
    class_style = CLASSES[ch_class]["style"]
    base = (
        "2D digital illustration, chibi RPG fantasy style, mobile game asset, flat UI style, "
        "front view, neutral pose, male, slim stylized proportions, smooth clean outlines, soft shading, "
        "no background"
    )

    # Base do personagem: apenas cueca
    parts = ["wearing only underpants"]

    # Itens ativos
    if "boots" in active_items:
        parts.append(f"{material_name.lower()} boots ({material_desc})")
    if "pants" in active_items:
        parts.append(f"{material_name.lower()} pants or greaves ({material_desc})")
    if "gloves" in active_items:
        parts.append(f"{material_name.lower()} gloves or gauntlets ({material_desc})")
    if "body" in active_items:
        if ch_class == "Mage":
            parts.append(f"{material_name.lower()} robe ({material_desc}) with class motifs")
        else:
            parts.append(f"{material_name.lower()} body armor ({material_desc})")
    if "helmet" in active_items:
        if ch_class == "Mage":
            parts.append(f"{material_name.lower()} wizard hat ({material_desc})")
        else:
            parts.append(f"{material_name.lower()} helmet ({material_desc})")
    if "weapon" in active_items:
        weapon = CLASSES[ch_class]["weapon"]
        parts.append(f"{material_name.lower()} {weapon} ({material_desc})")

    enforce = (
        "consistent proportions, single character centered, full body visible, "
        "clear silhouette, professional illustration"
    )

    final = f"{base}; {class_style}; " + "; ".join(parts) + f"; {enforce}"
    return final

def build_negative_prompt(active_items: list[str]) -> str:
    """
    Proíbe peças não pertencentes ao estágio atual.
    """
    all_items = {"boots","pants","gloves","body","helmet","weapon"}
    forbidden = sorted(list(all_items - set(active_items)))
    forbid_text = ", ".join([f"no {x}" for x in forbidden]) if forbidden else ""
    neg = NEGATIVE_BASE
    if forbid_text:
        neg = f"{neg}, {forbid_text}"
    # Evitar elementos fora do escopo:
    neg += ", cape, shield, multiple weapons, extra accessories"
    return neg

# =========================
# CLIENTE COMFYUI (REST)
# =========================
def queue_prompt_and_wait(payload: dict, timeout=180):
    """
    Envia prompt (workflow) ao ComfyUI, aguarda término e retorna lista de (filename, subfolder).
    """
    # 1) Enfileirar
    r = requests.post(f"{COMFY_HOST}/prompt", json=payload)
    r.raise_for_status()
    prompt_id = r.json()["prompt_id"]

    # 2) Aguardar histórico pronto
    t0 = time.time()
    while True:
        h = requests.get(f"{COMFY_HOST}/history/{prompt_id}")
        if h.status_code == 200:
            hist = h.json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                if entry.get("status", {}).get("completed"):
                    # Encontrar nós SaveImage
                    outputs = entry.get("outputs", {})
                    images = []
                    for node_id, node_out in outputs.items():
                        for im in node_out.get("images", []):
                            images.append((im["filename"], im.get("subfolder",""), im.get("type","output")))
                    return images
        if time.time() - t0 > timeout:
            raise TimeoutError("Tempo excedido aguardando resultado do ComfyUI.")
        time.sleep(0.5)

def download_image(filename: str, img_type="output", subfolder=""):
    """
    Baixa imagem do ComfyUI pelo endpoint /view.
    """
    params = {"filename": filename, "type": img_type, "subfolder": subfolder}
    rv = requests.get(f"{COMFY_HOST}/view", params=params)
    rv.raise_for_status()
    return Image.open(io.BytesIO(rv.content)).convert("RGBA")

def workflow_txt2img(prompt_text: str, negative_text: str, seed: int):
    """
    Monta um workflow mínimo (txt2img) para SD 1.x no ComfyUI.
    Ajuste ckpt_name, sampler, scheduler, steps, cfg, size nas constantes.
    """
    # IDs de nós arbitrárias e estáveis neste template
    # 1: CheckpointLoaderSimple
    # 2: CLIPTextEncode (pos)
    # 3: CLIPTextEncode (neg)
    # 4: EmptyLatentImage
    # 5: KSampler
    # 6: VAEDecode
    # 7: SaveImage
    return {
        "prompt": {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": { "ckpt_name": CKPT_NAME }
            },
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": { "text": prompt_text, "clip": [ "1", 1 ] }
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": { "text": negative_text, "clip": [ "1", 1 ] }
            },
            "4": {
                "class_type": "EmptyLatentImage",
                "inputs": { "width": WIDTH, "height": HEIGHT, "batch_size": 1 }
            },
            "5": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": STEPS,
                    "cfg": CFG,
                    "sampler_name": SAMPLER,
                    "scheduler": SCHEDULER,
                    "denoise": 1.0,
                    "model": [ "1", 0 ],
                    "positive": [ "2", 0 ],
                    "negative": [ "3", 0 ],
                    "latent_image": [ "4", 0 ]
                }
            },
            "6": {
                "class_type": "VAEDecode",
                "inputs": { "samples": [ "5", 0 ], "vae": [ "1", 2 ] }
            },
            "7": {
                "class_type": "SaveImage",
                "inputs": { "images": [ "6", 0 ], "filename_prefix": "chibi_rpg" }
            }
        },
        "client_id": "chibi-batch"
    }

# =========================
# UTILITÁRIOS DE IMAGEM
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def to_transparent(img: Image.Image) -> Image.Image:
    """
    Remove fundo com rembg e retorna RGBA.
    """
    out = rembg_remove(img.convert("RGBA"))
    if isinstance(out, bytes):
        out = Image.open(io.BytesIO(out)).convert("RGBA")
    else:
        out = out.convert("RGBA")
    return out

def feather_alpha(alpha: np.ndarray, r: int) -> np.ndarray:
    if r <= 0: 
        return alpha
    from scipy.ndimage import gaussian_filter  # opcional: se não quiser depender do scipy, mantenha FEATHER=0
    return gaussian_filter(alpha.astype(np.float32), sigma=r).clip(0,255).astype(np.uint8)

def extract_delta_piece(prev_rgba: Image.Image, curr_rgba: Image.Image, thr=12, feather=1) -> Image.Image:
    """
    Extrai apenas o que mudou entre prev e curr (peça adicionada).
    Retorna RGBA com pixels inalterados transparentes.
    """
    prev = prev_rgba.convert("RGBA")
    curr = curr_rgba.convert("RGBA")
    # Igualar dimensões
    if prev.size != curr.size:
        curr = curr.resize(prev.size, Image.LANCZOS)

    pa = np.array(prev)
    ca = np.array(curr)

    # Diferença absoluta por canal (RGB)
    diff = np.abs(ca[:,:,:3].astype(np.int16) - pa[:,:,:3].astype(np.int16)).astype(np.uint8)
    dsum = diff.sum(axis=2)  # [H,W], 0..765

    mask = (dsum > thr).astype(np.uint8) * 255  # 0/255
    if feather > 0:
        try:
            mask = feather_alpha(mask, feather)
        except Exception:
            pass

    # Aplicar máscara no curr
    out = np.zeros_like(ca)
    out[:,:,:3] = ca[:,:,:3]
    out[:,:,3] = mask  # alpha
    return Image.fromarray(out, mode="RGBA")

def save_png(img: Image.Image, path: str):
    img.save(path, format="PNG", optimize=True)

# =========================
# GERADOR
# =========================
def deterministic_seed(*parts) -> int:
    h = hashlib.sha256(("::".join(map(str, parts))).encode("utf-8")).hexdigest()
    return int(h[:15], 16) % (2**31 - 1)

def wait_for_server(url, timeout=30):
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(url)
            if response.status_code == 200:
                print("Server is ready.")
                return True
        except requests.exceptions.ConnectionError:
            time.sleep(1)
    print("Server did not start within the timeout period.")
    return False

def run_generation():
    ensure_dir(OUT_DIR)
    raw_dir = os.path.join(OUT_DIR, "_raw")
    ensure_dir(raw_dir)

    if not wait_for_server(COMFY_HOST):
        return

    for ch_class in CLASSES.keys():
        class_seed = deterministic_seed(ch_class, "base")
        for material_name, material_desc in MATERIALS:
            mat_dir = os.path.join(OUT_DIR, ch_class, material_name)
            ensure_dir(mat_dir)
            ensure_dir(os.path.join(mat_dir, "stages"))
            ensure_dir(os.path.join(mat_dir, "pieces"))

            prev_stage_img_t = None  # transparente do estágio anterior (para delta)
            prev_stage_path = None

            for stage_name, active_items in STAGES:
                # Prompts
                pos = build_positive_prompt(ch_class, material_name, material_desc, active_items)
                neg = build_negative_prompt(active_items)

                # Workflow e envio
                wf = workflow_txt2img(pos, neg, seed=class_seed)
                images = queue_prompt_and_wait(wf)

                if not images:
                    raise RuntimeError("Nenhuma imagem retornada pelo ComfyUI.")

                # Baixa a primeira imagem gerada
                fname, subf, typ = images[0]
                img = download_image(fname, img_type=typ, subfolder=subf)

                # Salva RAW (sem transparência) para auditoria
                raw_path = os.path.join(raw_dir, f"{ch_class}_{material_name}_{stage_name}.png")
                ensure_dir(os.path.dirname(raw_path))
                save_png(img, raw_path)

                # Remove fundo -> transparente
                img_t = to_transparent(img)

                # Salva estágio composto
                stage_path = os.path.join(mat_dir, "stages", f"{stage_name}.png")
                save_png(img_t, stage_path)

                # Se não é o primeiro estágio, extrai delta da peça
                if prev_stage_img_t is not None:
                    delta = extract_delta_piece(prev_stage_img_t, img_t, thr=CHANGE_THRESHOLD, feather=FEATHER)

                    # Nome da peça adicionada neste estágio
                    # (por construção dos STAGES, a peça nova é a última da lista active_items)
                    new_piece = None
                    if active_items:
                        # encontra peça que não estava no estágio anterior
                        prev_items = [its for _, its in STAGES if _ == stage_name]
                        # mas precisamos explicitamente comparar com estágio anterior real:
                        # vamos obter a lista do estágio anterior a partir da enumeração de STAGES
                        idx = [i for i,(n,_) in enumerate(STAGES) if n == stage_name][0]
                        prev_items_list = STAGES[idx-1][1]
                        new = list(set(active_items) - set(prev_items_list))
                        new_piece = new[0] if new else active_items[-1]

                    piece_name = new_piece or "piece"
                    piece_path = os.path.join(mat_dir, "pieces", f"{stage_name}_{piece_name}.png")
                    save_png(delta, piece_path)

                # Atualiza referência para próximo delta
                prev_stage_img_t = img_t
                prev_stage_path = stage_path

    print(f"Concluído. Saída em: {OUT_DIR}")

if __name__ == "__main__":
    run_generation()
