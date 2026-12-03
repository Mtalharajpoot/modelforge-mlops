import sys, json
from pathlib import Path
sys.path.insert(0, ".")
import src

import torch
import pandas as pd
import mlflow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import classification_report

from app.inference import load_champion
from src.dataset import get_loaders
from src.evaluate import evaluate
from src.preprocessing import eval_transform

Path("outputs").mkdir(exist_ok=True)
model, classes, manifest = load_champion()
print("Final evaluation of Champion", manifest["version"], "on the held-out TEST set")

loaders = get_loaders(batch_size=16)
res = evaluate(model, loaders["test"], classes)

# har test image ki prediction (error analysis ke liye)
df = pd.read_csv("data/dataset_manifest.csv")
test = df[df.split == "test"].reset_index(drop=True)
rows = []
model.eval()
with torch.no_grad():
    for r in test.itertuples():
        x = eval_transform(Image.open(r.path).convert("RGB")).unsqueeze(0)
        p = torch.softmax(model(x), dim=1)[0]
        conf, idx = p.max(0)
        rows.append({"path": r.path, "actual": r.label,
                     "predicted": classes[idx.item()],
                     "confidence": round(float(conf), 4)})
pred = pd.DataFrame(rows)
pred["correct"] = pred["actual"] == pred["predicted"]
pred.to_csv("outputs/test_predictions.csv", index=False)

issues = pred[(~pred["correct"]) | (pred["confidence"] < 0.6)].sort_values("confidence")
issues.to_csv("outputs/error_analysis_candidates.csv", index=False)

report = classification_report(pred["actual"], pred["predicted"], labels=classes, digits=3)
Path("outputs/test_classification_report.txt").write_text(report, encoding="utf-8")

metrics = {
    "model_version": manifest["version"],
    "test_samples": int(len(pred)),
    "test_accuracy": res["accuracy"],
    "test_macro_f1": res["macro_f1"],
    "test_loss": res["loss"],
    "per_class": res["per_class"],
    "confusion_matrix": res["confusion_matrix"],
    "misclassified": int((~pred["correct"]).sum()),
    "low_confidence_below_0_6": int((pred["confidence"] < 0.6).sum()),
}
json.dump(metrics, open("outputs/test_metrics.json", "w"), indent=2)

# confusion matrix picture
cm = res["confusion_matrix"]
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(classes)))
ax.set_xticklabels(classes)
ax.set_yticks(range(len(classes)))
ax.set_yticklabels(classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, cm[i][j], ha="center", va="center")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Champion {manifest['version']} - TEST confusion matrix")
plt.tight_layout()
plt.savefig("outputs/test_confusion_matrix.png", dpi=120)
plt.close()

# galat/uncertain images ka grid
show = issues.head(16)
if len(show):
    cols = 4
    rws = (len(show) + cols - 1) // cols
    fig, axes = plt.subplots(rws, cols, figsize=(12, 3.2 * rws))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for ax in axes:
        ax.axis("off")
    for ax, r in zip(axes, show.itertuples()):
        ax.imshow(Image.open(r.path).convert("RGB"))
        ax.set_title(f"actual: {r.actual}\npred: {r.predicted} ({r.confidence:.2f})", fontsize=9)
    plt.tight_layout()
    plt.savefig("outputs/error_cases_grid.png", dpi=110)
    plt.close()

# MLflow run
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("AIRI_Task6_ModelForge")
with mlflow.start_run(run_name="champion_v1_final_test_evaluation"):
    mlflow.set_tags({"trial_type": "final_test_evaluation", "version": manifest["version"]})
    mlflow.log_metrics({"test_accuracy": res["accuracy"], "test_macro_f1": res["macro_f1"],
                        "test_loss": res["loss"]})
    for f in ["outputs/test_metrics.json", "outputs/test_confusion_matrix.png",
              "outputs/test_classification_report.txt", "outputs/test_predictions.csv"]:
        mlflow.log_artifact(f)

print(report)
print(f"TEST accuracy={res['accuracy']:.4f} macro_f1={res['macro_f1']:.4f} "
      f"| misclassified={metrics['misclassified']} | low confidence (<0.6)={metrics['low_confidence_below_0_6']}")
print("Cases to review (errors or low confidence):", len(issues))