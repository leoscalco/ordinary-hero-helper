## How to run the Chibi RPG library generator (no base assets or masks)

### 1) Start the ComfyUI server on port 8188

```bash
cd ComfyUI
python main.py --port 8188 --listen 127.0.0.1 --lowvram --disable-auto-launch
```

Keep this running. The generator will talk to it over HTTP.

### 2) Install Python dependencies (in another terminal at the repo root)

```bash
python -m pip install -r requirements.txt
```

### 3) Provide a base body image (or auto‑create a placeholder)

- Preferred: drop a neutral 512×512 PNG at `base_body.png` (repo root). The tool will copy it to `assets/base/<Class>.png` the first time it runs.
- For a quick smoke test, create a transparent placeholder:

```bash
python - <<'PY'
from PIL import Image
Image.new('RGBA',(512,512),(0,0,0,0)).save('base_body.png')
PY
```

### 4) Create coarse masks automatically (alpha = edit area)

This generates simple rectangular masks that are “good enough” to validate the pipeline. You can refine them later.

```bash
python - <<'PY'
from PIL import Image, ImageDraw; import os
os.makedirs('masks', exist_ok=True); W=H=512
def mk(name, boxes):
    im=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(im)
    for b in boxes: d.rectangle(b, fill=(255,255,255,255))
    im.save(f'masks/{name}.png')
mk('boots',  [(0,int(H*0.72),W,H)])
mk('pants',  [(int(W*0.25),int(H*0.48),int(W*0.75),H)])
mk('chest',  [(int(W*0.25),int(H*0.25),int(W*0.75),int(H*0.60))])
mk('gloves', [(0,int(H*0.45),int(W*0.2),int(H*0.65)), (int(W*0.8),int(H*0.45),W,int(H*0.65))])
mk('helmet', [(int(W*0.30),0,int(W*0.70),int(H*0.25))])
mk('weapon', [(int(W*0.78),int(H*0.20),W,int(H*0.82))])
PY
```

Files created: `masks/boots.png`, `masks/pants.png`, `masks/chest.png`, `masks/gloves.png`, `masks/helmet.png`, `masks/weapon.png`.

### 5) Add a checkpoint to ComfyUI

- Copy a model file (e.g., `v1-5-pruned-emaonly.safetensors`) into `ComfyUI/models/checkpoints/`.

### 6) Run the generator

Basic run (all classes and materials, saves stages and pieces):

```bash
python generate_library.py \
  --server http://127.0.0.1:8188 \
  --ckpt v1-5-pruned-emaonly.safetensors \
  --steps 6 --cfg 6.5 --denoise 0.55 \
  --pieces --loglevel INFO
```

Faster debug (single class/material with extra logs):

```bash
python generate_library.py \
  --server http://127.0.0.1:8188 \
  --ckpt v1-5-pruned-emaonly.safetensors \
  --classes Warrior --materials Leather \
  --steps 4 --timeout 600 --pieces --loglevel DEBUG
```

CLI options:

- `--classes`: comma list (default: Warrior,Mage,Archer)
- `--materials`: comma list (default: Leather,Iron,Copper,Silver,Gold,Diamond,Mithril)
- `--steps`: sampler steps per stage
- `--cfg`: CFG scale
- `--denoise`: inpaint denoise strength (0..1)
- `--pieces`: also save isolated “piece-only” deltas
- `--timeout`: seconds to wait per stage
- `--loglevel`: DEBUG/INFO/…

### 7) Output structure

- Stages: `out/<Class>/<Material>/stages/##_<stage>.png`
- Pieces: `out/<Class>/<Material>/pieces/##_<stage>.png`

### Notes and troubleshooting

- The pipeline uploads inputs to ComfyUI’s `input/` and references them by filename; your local file paths don’t need to be under `ComfyUI/input`.
- Masks must have an alpha channel: opaque where you want edits; transparent elsewhere. The generator reads the alpha channel for inpainting.
- If the ComfyUI UI shows a quick “Failed”, restart the server with the command above and ensure your checkpoint filename is correct.
- `cartoonxl_v10.safetensors` is slower than SD1.5; if iterating, use `v1-5-pruned-emaonly.safetensors` with fewer `--steps`.
- Determinism: seeds are fixed per class with stage-specific offsets to preserve identity across stages and materials.


