import io
import time
from typing import Dict, List, Optional

import requests
import logging
from PIL import Image
from pathlib import Path


class ComfyClient:
    """
    Minimal ComfyUI HTTP client to submit prompts and fetch generated images.

    - Uses /prompt to queue a workflow graph
    - Polls /history/{prompt_id} until images are available
    - Retrieves images from /view using metadata returned by history
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8188", request_timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.request_timeout = request_timeout

    def queue_prompt(self, prompt: Dict, client_id: str) -> str:
        logging.debug("POST /prompt client_id=%s nodes=%d", client_id, len(prompt))
        resp = self.session.post(
            f"{self.base_url}/prompt",
            json={"prompt": prompt, "client_id": client_id},
            timeout=self.request_timeout,
        )
        try:
            resp.raise_for_status()
        except requests.HTTPError as e:  # noqa: BLE001
            # Include server-provided error text to aid debugging
            raise requests.HTTPError(f"{e} | body: {resp.text}", response=resp) from None
        prompt_id = resp.json()["prompt_id"]
        logging.info("queued prompt_id=%s", prompt_id)
        return prompt_id

    def upload_image_to_input(self, image_path: Path, dest_name: Optional[str] = None) -> None:
        """Uploads an image file into ComfyUI's input directory via REST.

        Many nodes (e.g., LoadImage/LoadImageMask) validate filenames against the input folder list.
        This ensures the server can resolve the filename we reference in the prompt.
        """
        dest = dest_name or image_path.name
        with image_path.open("rb") as f:
            files = {"image": (dest, f, "image/png")}
            data = {"subfolder": "", "type": "input"}
            r = self.session.post(f"{self.base_url}/upload/image", data=data, files=files, timeout=self.request_timeout)
            r.raise_for_status()

    def wait_for_images(self, prompt_id: str, timeout_s: int = 300, poll_s: float = 0.5) -> Dict[str, List[Image.Image]]:
        logging.debug("Polling /history/%s", prompt_id)
        deadline = time.time() + timeout_s
        last_error: Optional[str] = None
        while time.time() < deadline:
            try:
                h = self.session.get(f"{self.base_url}/history/{prompt_id}", timeout=self.request_timeout).json()
            except Exception as e:  # noqa: BLE001
                last_error = str(e)
                time.sleep(poll_s)
                continue

            if prompt_id not in h:
                time.sleep(poll_s)
                continue

            entry = h[prompt_id]
            status = entry.get("status", {})
            logging.debug("history status=%s node_status=%s", status.get("status"), status.get("exec_info"))
            # Node-level errors sometimes appear under 'node_errors'
            node_errors = entry.get("node_errors") or {}
            if status.get("status") == "error" or node_errors:
                raise RuntimeError(
                    f"Comfy error: {status.get('message')} | node_errors={node_errors}"
                )

            outputs = entry.get("outputs")
            if not outputs:
                time.sleep(poll_s)
                continue
            logging.debug("history outputs keys=%s", list(outputs.keys()))

            images_by_node: Dict[str, List[Image.Image]] = {}
            for node_name, node_out in outputs.items():
                if "images" not in node_out:
                    continue
                images: List[Image.Image] = []
                for meta in node_out["images"]:
                    # meta contains: filename, subfolder, type
                    img_bytes = self.session.get(f"{self.base_url}/view", params=meta, timeout=self.request_timeout).content
                    images.append(Image.open(io.BytesIO(img_bytes)).convert("RGBA"))
                if images:
                    images_by_node[node_name] = images
            if images_by_node:
                logging.debug("Received images for nodes: %s", list(images_by_node.keys()))
                return images_by_node
            time.sleep(poll_s)

        raise TimeoutError(f"Timeout waiting for Comfy results. Last error: {last_error}")

    def run(self, prompt: Dict, client_id: str, timeout_s: int = 300) -> Dict[str, List[Image.Image]]:
        prompt_id = self.queue_prompt(prompt=prompt, client_id=client_id)
        return self.wait_for_images(prompt_id=prompt_id, timeout_s=timeout_s)


