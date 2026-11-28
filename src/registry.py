import json, hashlib
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path="model_registry/champion_manifest.json"):
    return json.load(open(path))


def verify_checkpoint(ckpt_path, expected_sha256):
    actual = sha256_file(ckpt_path)
    if actual != expected_sha256:
        raise ValueError("Checkpoint checksum mismatch: model file is not the approved one.")
    return True