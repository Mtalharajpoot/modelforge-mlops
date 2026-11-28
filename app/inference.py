import sys
sys.path.insert(0, ".")
import src
import time
import torch
from PIL import Image, UnidentifiedImageError
from src.models import load_checkpoint
from src.registry import load_manifest, verify_checkpoint
from src.preprocessing import eval_transform

ALLOWED = {".jpg", ".jpeg", ".png"}


def load_champion(manifest_path="model_registry/champion_manifest.json"):
    m = load_manifest(manifest_path)
    verify_checkpoint(m["local_path"], m["sha256"])      # checksum pehle
    model, ckpt = load_checkpoint(m["local_path"])
    return model, ckpt["classes"], m


def predict_image(model, classes, image):
    """image: PIL.Image ya file path. Returns (label, confidence, latency_ms)."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        try:
            image = Image.open(image)
        except (UnidentifiedImageError, OSError):
            raise ValueError("Unsupported or corrupt image file.")
    img = image.convert("RGB")
    x = eval_transform(img).unsqueeze(0)
    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    latency = (time.perf_counter() - start) * 1000
    conf, idx = probs.max(0)
    return classes[idx.item()], float(conf), latency