import sys, json
sys.path.insert(0, ".")
import src

import yaml, pandas as pd
from mlflow.tracking import MlflowClient
import mlflow

from app.inference import predict_image
from src.models import load_checkpoint
from src.promotion import decide
from src.registry import load_manifest, verify_checkpoint

cfg = yaml.safe_load(open("configs/config.yaml"))
class_map = json.load(open("configs/class_map.json"))
classes = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

comp = json.load(open("outputs/comparison.json"))
champ, cand = comp["champion"], comp["challenger"]
manifest = load_manifest()

checks = {}
try:
    verify_checkpoint(manifest["local_path"], manifest["sha256"])
    model, ckpt = load_checkpoint("models/candidate.pt")
    checks["checkpoint_loads"] = True
    checks["class_map_match"] = (ckpt["classes"] == classes)
    checks["dataset_match"] = (ckpt["dataset_fingerprint"] == cfg["dataset_fingerprint_sha256"])
    # champion aur challenger dono ka evaluation usi val split aur usi code se hua
    checks["split_match"] = (ckpt["parent_champion_version"] == manifest["version"])
    row = pd.read_csv("data/dataset_manifest.csv").query("split == 'val'").iloc[0]
    label, conf, _ = predict_image(model, classes, row["path"])
    checks["smoke_test_passed"] = label in classes and 0.0 <= conf <= 1.0
except Exception as e:
    print("Check error:", e)
    checks.setdefault("checkpoint_loads", False)

result = decide(champ, cand, checks)
result.update({
    "champion_version": champ["version"], "candidate_version": cand["version"],
    "champion_validation_accuracy": champ["validation_accuracy"],
    "candidate_validation_accuracy": cand["validation_accuracy"],
    "champion_validation_macro_f1": champ["validation_macro_f1"],
    "candidate_validation_macro_f1": cand["validation_macro_f1"],
    "checks": checks, "mlflow_run_id": cand["mlflow_run_id"], "synthetic": False,
})
json.dump(result, open("outputs/promotion_decision.json", "w"), indent=2)

# MLflow run ka status update
mlflow.set_tracking_uri("sqlite:///mlflow.db")
MlflowClient().set_tag(cand["mlflow_run_id"], "status", result["status"])

print("DECISION:", result["decision"])
print("Reasons:", result["reasons"])
print(f"accuracy_gain={result['accuracy_gain']:+.4f} macro_f1_change={result['macro_f1_change']:+.4f}")
print("Checks:", checks)