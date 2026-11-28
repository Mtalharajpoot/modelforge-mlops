import sys, json
sys.path.insert(0, ".")
import src
import torch
from pathlib import Path
from src.registry import sha256_file

ckpt_path = Path("models/champion_v1.pt")
ckpt = torch.load(ckpt_path, map_location="cpu")
sha = sha256_file(ckpt_path)

manifest = {
    "name": "model-forge-classifier",
    "version": ckpt["version"],
    "architecture": ckpt["architecture"],
    "classes": ckpt["classes"],
    "validation_accuracy": ckpt["metrics"]["validation_accuracy"],
    "validation_macro_f1": ckpt["metrics"]["validation_macro_f1"],
    "parent_version": None,
    "dataset_fingerprint": ckpt["dataset_fingerprint"],
    "mlflow_run_id": ckpt["mlflow_run_id"],
    "local_path": "models/champion_v1.pt",
    "model_url": "TO_BE_SET_AFTER_GITHUB_RELEASE",
    "sha256": sha,
}

Path("model_registry").mkdir(exist_ok=True)
json.dump(manifest, open("model_registry/champion_manifest.json", "w"), indent=2)
json.dump([{"version": ckpt["version"], "sha256": sha, "status": "promoted",
            "note": "initial champion"}],
          open("model_registry/release_history.json", "w"), indent=2)
print(json.dumps(manifest, indent=2))