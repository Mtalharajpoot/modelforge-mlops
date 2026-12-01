import sys, json, shutil, os
from pathlib import Path
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("candidate_bundle")
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()

cand = json.load(open("outputs/candidate_metrics.json"))
champ = json.load(open("outputs/champion_metrics_val.json"))
decision = json.load(open("outputs/promotion_decision.json"))
class_map = json.load(open("configs/class_map.json"))
classes = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

# files copy
shutil.copy("models/candidate.pt", OUT / "candidate.pt")
shutil.copy("outputs/candidate_metrics.json", OUT / "candidate_metrics.json")
shutil.copy("outputs/champion_metrics_val.json", OUT / "champion_metrics.json")
shutil.copy("outputs/promotion_decision.json", OUT / "promotion_decision.json")
if Path("mlflow.db").exists():
    shutil.copy("mlflow.db", OUT / "mlflow.db")
if Path("mlruns").exists():
    shutil.copytree("mlruns", OUT / "mlflow_artifacts")

# per-class report
rows = [{"class": c, **cand["per_class"][c]} for c in classes]
pd.DataFrame(rows).to_csv(OUT / "class_report.csv", index=False)

# confusion matrix picture
cm = cand["confusion_matrix"]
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
ax.set_title(f"Challenger {cand['version']} - validation confusion matrix")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=120)
plt.close()

# human readable summary
summary = f"""# Candidate workflow summary

**Decision: {decision['decision']}** (status: {decision['status']})

Reasons: {'; '.join(decision['reasons'])}

| Metric | Champion {champ['version']} | Challenger {cand['version']} |
|---|---|---|
| Validation accuracy | {champ['validation_accuracy']:.4f} | {cand['validation_accuracy']:.4f} |
| Validation macro-F1 | {champ['validation_macro_f1']:.4f} | {cand['validation_macro_f1']:.4f} |
| CPU latency (ms) | {champ['cpu_latency_ms']:.1f} | {cand['cpu_latency_ms']:.1f} |
| Checkpoint size (MB) | - | {cand['checkpoint_size_mb']:.2f} |
| MLflow run ID | {champ['mlflow_run_id']} | {cand['mlflow_run_id']} |

Accuracy gain: {decision['accuracy_gain']:+.4f} | Macro-F1 change: {decision['macro_f1_change']:+.4f}

Checks: {decision['checks']}

Parent champion: {cand['parent_champion_version']} (sha256 {cand['parent_checkpoint_sha256']})
"""
(OUT / "workflow_summary.md").write_text(summary, encoding="utf-8")
print(summary)

gh = os.environ.get("GITHUB_STEP_SUMMARY")
if gh:
    with open(gh, "a", encoding="utf-8") as f:
        f.write(summary)
print("Bundle ready:", sorted(p.name for p in OUT.iterdir()))