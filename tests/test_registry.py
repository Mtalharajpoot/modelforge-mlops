import json
import pytest
from src.registry import sha256_file, verify_checkpoint


def test_checksum_ok(tmp_path):
    f = tmp_path / "m.pt"
    f.write_bytes(b"abc")
    assert verify_checkpoint(f, sha256_file(f))


def test_checksum_mismatch_fails_safely(tmp_path):
    f = tmp_path / "m.pt"
    f.write_bytes(b"abc")
    with pytest.raises(ValueError):
        verify_checkpoint(f, "0" * 64)


def test_class_map_matches_manifest():
    cm = json.load(open("configs/class_map.json"))
    classes = [c for c, _ in sorted(cm.items(), key=lambda kv: kv[1])]
    mf = json.load(open("model_registry/champion_manifest.json"))
    assert mf["classes"] == classes