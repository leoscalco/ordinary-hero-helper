import websocket
import uuid
import json
import urllib.request
import urllib.parse
from PIL import Image
import io
import random
import os
from tqdm import tqdm
from rembg import remove

# ComfyUI server address
server_address = "127.0.0.1:8188"
client_id = str(uuid.uuid4())

def queue_prompt(prompt, client_id):
    p = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(f"http://{server_address}/prompt", data=data)
    return json.loads(urllib.request.urlopen(req).read())

def get_image(filename, subfolder, folder_type):
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"http://{server_address}/view?{url_values}") as response:
        return response.read()

def get_history(prompt_id):
    with urllib.request.urlopen(f"http://{server_address}/history/{prompt_id}") as response:
        return json.loads(response.read())

def get_images(ws, prompt, client_id):
    prompt_id = queue_prompt(prompt, client_id)['prompt_id']
    output_images = {}
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    break #Execution is done
        else:
            continue #previews are binary data

    history = get_history(prompt_id)[prompt_id]
    for o in history['outputs']:
        for node_id in history['outputs']:
            node_output = history['outputs'][node_id]
            if 'images' in node_output:
                images_output = []
                for image in node_output['images']:
                    image_data = get_image(image['filename'], image['subfolder'], image['type'])
                    images_output.append(image_data)
                output_images[node_id] = images_output

    return output_images

def trim_and_resize_image(image_data, size=(100, 100)):
    image = Image.open(io.BytesIO(image_data))
    
    # Remove background
    image_no_bg = remove(image)
    
    # Get the bounding box of the non-transparent parts
    bbox = image_no_bg.getbbox()
    if bbox:
        # Crop the image to the bounding box
        image_cropped = image_no_bg.crop(bbox)
        
        # Resize the image
        image_resized = image_cropped.resize(size, Image.LANCZOS)
        return image_resized
    return None

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

if __name__ == "__main__":
    # Carregar o workflow
    with open('workflow.json', 'r') as f:
        prompt_template = json.load(f)

    # Lista de heróis
    heroes = [
        "Abaddon", "Alchemist", "Ancient Apparition", "Anti-Mage", "Arc Warden",
        "Axe", "Bane", "Batrider", "Beastmaster", "Bloodseeker",
    ]

    # Criar o diretório de saída
    output_dir = 'output'
    ensure_dir(output_dir)

    ws = websocket.WebSocket()
    ws.connect(f"ws://{server_address}/ws?clientId={client_id}")

    try:
        for hero_name in tqdm(heroes, desc="Generating images"):
            prompt = prompt_template.copy()
            
            # Modificar o prompt
            prompt["6"]["inputs"]["text"] = f"masterpiece, best quality, ultra-detailed, illustration, a (((chibi))) of {hero_name}, Dota 2 hero, full body, sitting, smiling, on a black background"
            
            # Modificar a semente
            prompt["3"]["inputs"]["seed"] = random.randint(0, 999999999999999)

            images = get_images(ws, prompt, client_id)
            
            for node_id in images:
                for image_data in images[node_id]:
                    # Processar e salvar a imagem
                    processed_image = trim_and_resize_image(image_data)
                    if processed_image:
                        processed_image.save(os.path.join(output_dir, f"{hero_name}.png"))

    finally:
        ws.close()
