import sys, json, shutil, tempfile, subprocess
from pathlib import Path
sys.path.insert(0, ".")

from app.inference import load_champion
from src.registry import sha256_file

MANIFEST = Path("model_registry/champion_manifest.json")
original = MANIFEST.read_text(encoding="utf-8")
orig = json.loads(original)
log = []


def active(label):
    model, classes, m = load_champion()
    log.append({"step": label, "active_version": m["version"],
                "checkpoint_sha256": m["sha256"]})
    print(f"{label}: active model = {m['version']} (sha256 {m['sha256'][:12]}...)")
    return m


def restore():
    """Purana manifest git se wapas lao (rollback)."""
    subprocess.run(["git", "checkout", "--", str(MANIFEST)], check=False)
    if json.loads(MANIFEST.read_text(encoding="utf-8")) != orig:
        MANIFEST.write_text(original, encoding="utf-8")


try:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1. Normal state
        active("1. Before drill (approved champion)")

        # 2. DRILL: manifest ko rejected candidate par point karo (sirf demo)
        cand_copy = tmp / "candidate_drill.pt"
        shutil.copy("models/candidate.pt", cand_copy)
        drill = dict(orig)
        drill.update({"version": "v1.1.0-DRILL", "parent_version": orig["version"],
                      "local_path": str(cand_copy), "sha256": sha256_file(cand_copy)})
        MANIFEST.write_text(json.dumps(drill, indent=2), encoding="utf-8")
        active("2. DRILL (manifest points to REJECTED candidate)")

        # 3. ROLLBACK: purana manifest restore
        restore()
        m = active("3. After rollback (manifest restored)")
        assert m["version"] == orig["version"], "Rollback failed"

        # 4. Checksum mismatch: model load se inkaar karna chahiye
        bad_copy = tmp / "tampered.pt"
        shutil.copy(orig["local_path"], bad_copy)
        bad = dict(orig)
        bad.update({"local_path": str(bad_copy), "sha256": "0" * 64})
        MANIFEST.write_text(json.dumps(bad, indent=2), encoding="utf-8")
        try:
            load_champion()
            result = "UNEXPECTED: model loaded despite wrong checksum"
        except ValueError as e:
            result = "Refused safely: " + str(e)
        log.append({"step": "4. Checksum mismatch test", "result": result})
        print("4. Checksum mismatch test:", result)
finally:
    restore()

final = json.loads(MANIFEST.read_text(encoding="utf-8"))
print("\nFinal manifest version on disk:", final["version"])

Path("outputs").mkdir(exist_ok=True)
json.dump({
    "note": ("DRILL ONLY. The v1.1.0 candidate was REJECTED by the promotion gate "
             "and was never promoted or released. It was used here only to demonstrate "
             "the rollback procedure."),
    "steps": log,
    "final_active_version": final["version"],
}, open("outputs/rollback_demo.json", "w"), indent=2)
print("Saved outputs/rollback_demo.json")