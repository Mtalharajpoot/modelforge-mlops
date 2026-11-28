import time
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_recall_fscore_support, confusion_matrix)


def evaluate(model, loader, class_names):
    model.eval()
    crit = nn.CrossEntropyLoss()
    total_loss, ys, ps = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            total_loss += crit(out, y).item() * len(y)
            ys += y.tolist()
            ps += out.argmax(1).tolist()
    n = len(ys)
    p, r, f, _ = precision_recall_fscore_support(
        ys, ps, labels=list(range(len(class_names))), zero_division=0)
    return {
        "loss": total_loss / n,
        "accuracy": float(accuracy_score(ys, ps)),
        "macro_f1": float(f1_score(ys, ps, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                      for i, c in enumerate(class_names)},
        "confusion_matrix": confusion_matrix(ys, ps, labels=list(range(len(class_names)))).tolist(),
    }


def cpu_latency_ms(model, img_size=224, runs=30):
    model.eval()
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(5):          # warm-up
            model(x)
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t) * 1000)
    return float(np.mean(times))