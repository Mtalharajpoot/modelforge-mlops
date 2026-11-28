import sys
sys.path.insert(0, ".")
from app.inference import load_champion, predict_image
import pandas as pd

model, classes, m = load_champion()
print("Loaded champion:", m["version"], "| sha256 ok")

df = pd.read_csv("data/dataset_manifest.csv")
test = df[df.split == "test"].sample(6, random_state=1)
for r in test.itertuples():
    label, conf, ms = predict_image(model, classes, r.path)
    print(f"actual={r.label:8s} predicted={label:8s} conf={conf:.2f} latency={ms:.1f}ms")