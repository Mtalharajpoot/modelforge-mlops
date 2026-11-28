import random, shutil
from pathlib import Path
from PIL import Image

SEED = 42
PER_CLASS = 200
CLASSES = ["paper", "plastic", "metal"]
RAW = Path("data/raw/Garbage classification/Garbage classification")
OUT = Path("data/subset")

random.seed(SEED)

for cls in CLASSES:
    src = RAW / cls
    good = []
    for p in sorted(src.glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        try:
            with Image.open(p) as im:
                im.convert("RGB").load()   # corrupt image pakadne ke liye
            good.append(p)
        except Exception:
            print("Corrupt, skipped:", p)
    random.shuffle(good)
    picked = good[:PER_CLASS]
    (OUT / cls).mkdir(parents=True, exist_ok=True)
    for p in picked:
        shutil.copy(p, OUT / cls / p.name)
    print(cls, "available:", len(good), "picked:", len(picked))