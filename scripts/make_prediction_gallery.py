import sys
from pathlib import Path
sys.path.insert(0, ".")

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from app.inference import load_champion, predict_image

model, classes, manifest = load_champion()
df = pd.read_csv("data/dataset_manifest.csv")
test = df[df.split == "test"]
pick = test.groupby("label").head(5).reset_index(drop=True)   # 15 images

out = Path("screenshots/predictions")
out.mkdir(parents=True, exist_ok=True)

rows = []
for i, r in enumerate(pick.itertuples(), 1):
    img = Image.open(r.path).convert("RGB")
    label, conf, ms = predict_image(model, classes, img)
    ok = label == r.label
    fig, ax = plt.subplots(figsize=(5, 5.6))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(
        f"Predicted: {label}  ({conf * 100:.1f}%)\n"
        f"Actual: {r.label}  |  {'CORRECT' if ok else 'WRONG'}",
        color="green" if ok else "red", fontsize=12)
    fig.text(0.5, 0.02,
             f"Champion {manifest['version']} | latency {ms:.1f} ms | held-out test image",
             ha="center", fontsize=9)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(out / f"prediction_{i:02d}.png", dpi=110)
    plt.close()
    rows.append({"n": i, "file": Path(r.path).name, "actual": r.label,
                 "predicted": label, "confidence": round(conf, 4),
                 "latency_ms": round(ms, 2), "correct": ok})
    print(f"{i:02d} actual={r.label:8s} predicted={label:8s} conf={conf:.2f} {'OK' if ok else 'WRONG'}")

pd.DataFrame(rows).to_csv("outputs/prediction_gallery.csv", index=False)
print("Correct:", sum(x["correct"] for x in rows), "of", len(rows))
print("Saved images in", out)