from PIL import Image, ImageDraw
from pathlib import Path

WIDTH = HEIGHT = 768
out_dir = Path("masks")
out_dir.mkdir(parents=True, exist_ok=True)

# Helper to create L mask with black background

def create_mask(filename: str, boxes: list[tuple[int, int, int, int]]):
    mask = Image.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        draw.rectangle(box, fill=255)
    mask.save(out_dir / filename)

# Approximate regions (tune later as needed)
# Coordinates: (left, top, right, bottom)
create_mask("boots.png", [(240, 580, 528, 740)])
create_mask("pants.png", [(260, 400, 508, 600)])
create_mask("chest.png", [(250, 240, 520, 420)])
create_mask("gloves.png", [(140, 300, 220, 420), (548, 300, 628, 420)])
create_mask("helmet.png", [(280, 120, 488, 220)])
create_mask("weapon.png", [(600, 260, 720, 660)])

print(f"Masks written to {out_dir.resolve()}")
