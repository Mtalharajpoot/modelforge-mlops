import io
import sys
import time
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402

import torch  # noqa: E402
import mlflow  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402
from src.models import load_checkpoint  # noqa: E402
from src.registry import load_manifest, verify_checkpoint  # noqa: E402
from src.preprocessing import eval_transform  # noqa: E402

ALLOWED = {".jpg", ".jpeg", ".png"}
MAX_BYTES = 5 * 1024 * 1024


def load_champion(manifest_path=None):
    """Manifest padho, checkpoint (zarurat ho to release se download), checksum verify, model load."""
    manifest_path = manifest_path or (ROOT / "model_registry" / "champion_manifest.json")
    m = load_manifest(str(manifest_path))
    ckpt_path = ROOT / m["local_path"]
    if not ckpt_path.exists():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(m["model_url"], ckpt_path)
    try:
        verify_checkpoint(ckpt_path, m["sha256"])
    except ValueError:
        ckpt_path.unlink(missing_ok=True)
        raise
    model, ckpt = load_checkpoint(ckpt_path)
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


# ---------------- MLflow tracing ----------------

def setup_tracing(uri="sqlite:///mlflow.db", experiment="AIRI_Task6_Inference"):
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


def request_hash(data: bytes) -> str:
    """Anonymized request ID: image ka hash, raw image kabhi trace me nahi jati."""
    return hashlib.sha256(data).hexdigest()[:16]


def traced_predict(model, classes, manifest, file_name, data):
    ext = Path(file_name).suffix.lower()
    with mlflow.start_span(name="image_inference") as span:
        req = request_hash(data)
        span.set_inputs({"request_id": req, "file_ext": ext, "size_bytes": len(data)})
        span.set_attribute("model_version", manifest["version"])
        span.set_attribute("checkpoint_sha256", manifest["sha256"])
        start = time.perf_counter()

        with mlflow.start_span(name="validate_input"):
            if ext not in ALLOWED:
                raise ValueError("Unsupported file type. Please upload a JPG or PNG image.")
            if len(data) == 0:
                raise ValueError("The uploaded file is empty.")
            if len(data) > MAX_BYTES:
                raise ValueError("Image is too large (max 5 MB).")
            try:
                img = Image.open(io.BytesIO(data))
                img.load()
                img = img.convert("RGB")
            except Exception:
                raise ValueError("The file could not be read as an image.")

        with mlflow.start_span(name="preprocess") as pre:
            pre.set_attribute("input_size", f"{img.width}x{img.height}")
            x = eval_transform(img).unsqueeze(0)
            pre.set_attribute("tensor_shape", str(tuple(x.shape)))

        with mlflow.start_span(name="model_forward"):
            t0 = time.perf_counter()
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0]
            model_ms = (time.perf_counter() - t0) * 1000

        conf, idx = probs.max(0)
        label = classes[idx.item()]
        total_ms = (time.perf_counter() - start) * 1000
        span.set_outputs({"class": label, "confidence": round(float(conf), 4)})
        span.set_attribute("latency_ms", round(model_ms, 2))
        span.set_attribute("total_ms", round(total_ms, 2))
        return {"label": label, "confidence": float(conf),
                "latency_ms": model_ms, "request_id": req}