import sys, json
from pathlib import Path

REQUIRED = ["name", "version", "architecture", "classes", "validation_accuracy",
            "validation_macro_f1", "mlflow_run_id", "sha256"]

mf = json.load(open("model_registry/champion_manifest.json"))
cm = json.load(open("configs/class_map.json"))
classes = [c for c, _ in sorted(cm.items(), key=lambda kv: kv[1])]

problems = [f"missing key: {k}" for k in REQUIRED if k not in mf]
if mf.get("classes") != classes:
    problems.append("manifest classes do not match class_map.json")
if len(str(mf.get("sha256", ""))) != 64:
    problems.append("sha256 is not a 64-character hash")

report = {"manifest_version": mf.get("version"), "valid": not problems, "problems": problems}
Path("reports").mkdir(exist_ok=True)
json.dump(report, open("reports/validation_report.json", "w"), indent=2)
print(report)
sys.exit(1 if problems else 0)