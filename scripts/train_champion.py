import sys, json, copy, subprocess
from pathlib import Path
sys.path.insert(0, ".")
import src  # TORCH_HOME set karta hai

import torch, yaml
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow

from src.dataset import get_loaders
from src.models import build_model, freeze_backbone, count_params, ARCH
from src.evaluate import evaluate, cpu_latency_ms
from src.preprocessing import MEAN, STD, RESIZE, IMG_SIZE

cfg = yaml.safe_load(open("configs/config.yaml"))
class_map = json.load(open("configs/class_map.json"))
classes = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

EPOCHS, BATCH, LR = 4, 16, 1e-3
VERSION = "v1.0.0"
SEED = cfg["seed"]
Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

torch.manual_seed(SEED)

def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"

loaders = get_loaders(batch_size=BATCH, seed=SEED)
model = build_model(len(classes), pretrained=True)
freeze_backbone(model)
total, trainable = count_params(model)
print(f"params total={total:,} trainable={trainable:,}")

opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
crit = nn.CrossEntropyLoss()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("AIRI_Task6_ModelForge")

with mlflow.start_run(run_name="champion_v1") as run:
    mlflow.log_params({
        "model": ARCH, "pretrained": "ImageNet", "seed": SEED, "epochs": EPOCHS,
        "batch_size": BATCH, "learning_rate": LR, "optimizer": "Adam",
        "frozen_layers": "model.features (all backbone)",
        "unfrozen_layers": "model.classifier",
        "trainable_params": trainable, "total_params": total,
        "dataset_url": cfg["dataset_url"],
        "dataset_fingerprint": cfg["dataset_fingerprint_sha256"],
        "classes": ",".join(classes),
    })
    mlflow.set_tags({"trial_type": "champion", "version": VERSION,
                     "parent_champion": "none", "git_commit": git_sha(),
                     "status": "candidate"})

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, best_epoch = -1.0, None, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        run_loss, n = 0.0, 0
        for x, y in loaders["train"]:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y)
            n += len(y)
        tr_loss = run_loss / n
        val = evaluate(model, loaders["val"], classes)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["accuracy"])
        mlflow.log_metrics({"train_loss": tr_loss, "val_loss": val["loss"],
                            "val_accuracy": val["accuracy"],
                            "val_macro_f1": val["macro_f1"]}, step=epoch)
        print(f"epoch {epoch}/{EPOCHS} train_loss={tr_loss:.4f} "
              f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} "
              f"val_f1={val['macro_f1']:.4f}")
        if val["accuracy"] > best_acc:
            best_acc, best_epoch = val["accuracy"], epoch
            best_state = copy.deepcopy(model.state_dict())

    # best model wapas load karke final validation metrics
    model.load_state_dict(best_state)
    val = evaluate(model, loaders["val"], classes)
    latency = cpu_latency_ms(model)

    ckpt_path = Path("models/champion_v1.pt")
    torch.save({
        "architecture": ARCH, "num_classes": len(classes),
        "classes": classes, "class_map": class_map,
        "preprocessing": {"mean": MEAN, "std": STD, "resize": RESIZE, "img_size": IMG_SIZE},
        "model_state": best_state, "version": VERSION,
        "metrics": {"validation_accuracy": val["accuracy"],
                    "validation_macro_f1": val["macro_f1"]},
        "dataset_fingerprint": cfg["dataset_fingerprint_sha256"],
        "seed": SEED, "best_epoch": best_epoch, "trial_type": "champion",
        "mlflow_run_id": run.info.run_id,
    }, ckpt_path)
    size_mb = ckpt_path.stat().st_size / 1e6

    metrics = {"version": VERSION, "best_epoch": best_epoch,
               "validation_accuracy": val["accuracy"],
               "validation_macro_f1": val["macro_f1"],
               "validation_loss": val["loss"],
               "per_class": val["per_class"],
               "cpu_latency_ms": latency, "checkpoint_size_mb": size_mb,
               "mlflow_run_id": run.info.run_id}
    json.dump(metrics, open("outputs/champion_metrics.json", "w"), indent=2)

    # confusion matrix
    cm = val["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Champion v1 - Validation confusion matrix")
    plt.tight_layout(); plt.savefig("outputs/champion_confusion_matrix.png", dpi=120); plt.close()

    # history chart
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["val_acc"]); ax[1].set_title("Validation accuracy"); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig("outputs/champion_history.png", dpi=120); plt.close()

    mlflow.log_metrics({"best_val_accuracy": val["accuracy"],
                        "best_val_macro_f1": val["macro_f1"],
                        "cpu_latency_ms": latency, "checkpoint_size_mb": size_mb})
    for f in ["outputs/champion_metrics.json", "outputs/champion_confusion_matrix.png",
              "outputs/champion_history.png", "configs/class_map.json",
              "configs/config.yaml", "data/dataset_manifest.csv", str(ckpt_path)]:
        mlflow.log_artifact(f)

    print("\nChampion v1 done.")
    print(f"val_accuracy={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f}")
    print(f"cpu_latency_ms={latency:.1f} checkpoint_size_mb={size_mb:.2f}")
    print("mlflow_run_id:", run.info.run_id)