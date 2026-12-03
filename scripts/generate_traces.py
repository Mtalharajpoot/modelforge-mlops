import sys, time
from pathlib import Path
sys.path.insert(0, ".")

import mlflow
import pandas as pd
from app.inference import load_champion, setup_tracing, traced_predict

setup_tracing()
model, classes, manifest = load_champion()
print("Active champion:", manifest["version"])

df = pd.read_csv("data/dataset_manifest.csv")
demo = df[df.split == "test"].groupby("label").head(4)    # 12 images

rows = []
for r in demo.itertuples():
    p = Path(r.path)
    res = traced_predict(model, classes, manifest, p.name, p.read_bytes())
    rows.append({"request_id": res["request_id"], "status": "OK", "actual": r.label,
                 "predicted": res["label"], "confidence": round(res["confidence"], 4),
                 "latency_ms": round(res["latency_ms"], 2), "error": ""})
    print(f"OK    actual={r.label:8s} predicted={res['label']:8s} conf={res['confidence']:.2f}")

invalid_cases = [("corrupt.jpg", b"this is not an image"),
                 ("notes.txt", b"hello"),
                 ("empty.png", b"")]
for name, data in invalid_cases:
    try:
        traced_predict(model, classes, manifest, name, data)
    except ValueError as e:
        rows.append({"request_id": "-", "status": "ERROR", "actual": "-", "predicted": "-",
                     "confidence": "", "latency_ms": "", "error": str(e)})
        print(f"ERROR input={name:12s} -> {e}")

try:
    mlflow.flush_trace_async_logging()
except Exception:
    time.sleep(3)

Path("outputs").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/inference_traces_export.csv", index=False)
print("\nTotal traces generated:", len(rows))