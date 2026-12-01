import sys, json, copy, subprocess
from pathlib import Path
sys.path.insert(0, ".")
import src

import torch, yaml
import torch.nn as nn
import mlflow

from src.dataset import get_loaders
from src.models import load_checkpoint, count_params, ARCH
from src.evaluate import evaluate, cpu_latency_ms
from src.registry import load_manifest, verify_checkpoint, sha256_file

cfg = yaml.safe_load(open("configs/config.yaml"))
class_map = json.load(open("configs/class_map.json"))
classes = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

EPOCHS, BATCH, LR = 2, 16, 1e-4
CAND_VERSION = "v1.1.0"
SEED = cfg["seed"]
torch.manual_seed(SEED)

def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"

# 1. Champion manifest padho aur checkpoint verify karo
manifest = load_manifest()
verify_checkpoint(manifest["local_path"], manifest["sha256"])
parent_sha = sha256_file(manifest["local_path"])
champ_model, ckpt = load_checkpoint(manifest["local_path"])

# 2. Compatibility checks (class map aur dataset)
assert ckpt["classes"] == classes, "Class mapping mismatch with champion"
assert ckpt["dataset_fingerprint"] == cfg["dataset_fingerprint_sha256"], "Dataset fingerprint mismatch"
print("Champion loaded:", manifest["version"], "| checksum OK | class map OK")

loaders = get_loaders(batch_size=BATCH, seed=SEED)

# 3. Champion ko usi validation split par evaluate karo (fair comparison)
champ_val = evaluate(champ_model, loaders["val"], classes)
champ_latency = cpu_latency_ms(champ_model)
print(f"Champion val_acc={champ_val['accuracy']:.4f} val_f1={champ_val['macro_f1']:.4f}")

# 4. Challenger = champion ki copy, sirf last block + classifier unfreeze
model = copy.deepcopy(champ_model)
for p in model.parameters():
    p.requires_grad = False
for p in model.features[-1].parameters():
    p.requires_grad = True
for p in model.classifier.parameters():
    p.requires_grad = True
total, trainable = count_params(model)
print(f"params total={total:,} trainable={trainable:,}")

opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
crit = nn.CrossEntropyLoss()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("AIRI_Task6_ModelForge")

with mlflow.start_run(run_name=f"challenger_{CAND_VERSION}") as run:
    mlflow.log_params({
        "model": ARCH, "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH,
        "learning_rate": LR, "optimizer": "Adam",
        "start_from": f"champion {manifest['version']} checkpoint (not ImageNet)",
        "frozen_layers": "model.features[:-1]",
        "unfrozen_layers": "model.features[-1] + model.classifier",
        "trainable_params": trainable, "total_params": total,
        "dataset_fingerprint": cfg["dataset_fingerprint_sha256"],
        "classes": ",".join(classes),
    })
    mlflow.set_tags({
        "trial_type": "challenger", "version": CAND_VERSION,
        "parent_champion_version": manifest["version"],
        "parent_checkpoint_sha256": parent_sha,
        "training_dataset_fingerprint": cfg["dataset_fingerprint_sha256"],
        "git_commit": git_sha(), "status": "candidate",
    })

    best_acc, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for m in model.features[:-1]:   # frozen blocks ke BatchNorm stats na badlein
            m.eval()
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
        mlflow.log_metrics({"train_loss": tr_loss, "val_loss": val["loss"],
                            "val_accuracy": val["accuracy"],
                            "val_macro_f1": val["macro_f1"]}, step=epoch)
        print(f"epoch {epoch}/{EPOCHS} train_loss={tr_loss:.4f} "
              f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} "
              f"val_f1={val['macro_f1']:.4f}")
        if val["accuracy"] > best_acc:
            best_acc, best_epoch = val["accuracy"], epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    val = evaluate(model, loaders["val"], classes)
    latency = cpu_latency_ms(model)

    cand_path = Path("models/candidate.pt")
    torch.save({
        "architecture": ARCH, "num_classes": len(classes),
        "classes": classes, "class_map": class_map,
        "preprocessing": ckpt["preprocessing"],
        "model_state": best_state, "version": CAND_VERSION,
        "metrics": {"validation_accuracy": val["accuracy"],
                    "validation_macro_f1": val["macro_f1"]},
        "dataset_fingerprint": cfg["dataset_fingerprint_sha256"],
        "seed": SEED, "best_epoch": best_epoch, "trial_type": "challenger",
        "parent_champion_version": manifest["version"],
        "parent_checkpoint_sha256": parent_sha,
        "training_dataset_fingerprint": cfg["dataset_fingerprint_sha256"],
        "mlflow_run_id": run.info.run_id,
    }, cand_path)
    size_mb = cand_path.stat().st_size / 1e6

    cand_metrics = {
        "version": CAND_VERSION, "best_epoch": best_epoch,
        "validation_accuracy": val["accuracy"], "validation_macro_f1": val["macro_f1"],
        "validation_loss": val["loss"], "per_class": val["per_class"],
        "confusion_matrix": val["confusion_matrix"],
        "cpu_latency_ms": latency, "checkpoint_size_mb": size_mb,
        "trainable_params": trainable, "epochs": EPOCHS,
        "parent_champion_version": manifest["version"],
        "parent_checkpoint_sha256": parent_sha,
        "mlflow_run_id": run.info.run_id,
    }
    champ_metrics = {
        "version": manifest["version"],
        "validation_accuracy": champ_val["accuracy"],
        "validation_macro_f1": champ_val["macro_f1"],
        "cpu_latency_ms": champ_latency,
        "mlflow_run_id": manifest["mlflow_run_id"],
    }
    comparison = {
        "champion": champ_metrics, "challenger": cand_metrics,
        "accuracy_gain": cand_metrics["validation_accuracy"] - champ_metrics["validation_accuracy"],
        "macro_f1_change": cand_metrics["validation_macro_f1"] - champ_metrics["validation_macro_f1"],
    }
    json.dump(cand_metrics, open("outputs/candidate_metrics.json", "w"), indent=2)
    json.dump(champ_metrics, open("outputs/champion_metrics_val.json", "w"), indent=2)
    json.dump(comparison, open("outputs/comparison.json", "w"), indent=2)

    mlflow.log_metrics({"best_val_accuracy": val["accuracy"],
                        "best_val_macro_f1": val["macro_f1"],
                        "cpu_latency_ms": latency, "checkpoint_size_mb": size_mb,
                        "accuracy_gain_vs_champion": comparison["accuracy_gain"]})
    for f in ["outputs/candidate_metrics.json", "outputs/champion_metrics_val.json",
              "outputs/comparison.json", str(cand_path)]:
        mlflow.log_artifact(f)

    print("\nChallenger done.")
    print(f"Champion   val_acc={champ_metrics['validation_accuracy']:.4f} val_f1={champ_metrics['validation_macro_f1']:.4f}")
    print(f"Challenger val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f} (best epoch {best_epoch})")
    print(f"accuracy_gain={comparison['accuracy_gain']:+.4f} macro_f1_change={comparison['macro_f1_change']:+.4f}")
    print("mlflow_run_id:", run.info.run_id)