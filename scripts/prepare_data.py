import json, random, hashlib, itertools
from pathlib import Path
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SEED = 42
CLASSES = ["metal", "paper", "plastic"]          # alphabetical order = class_map order
SUBSET = Path("data/subset")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
NEAR_DUP_THRESHOLD = 4                           # chhota number = zyada strict

def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dhash(p, size=8):
    """Image ka chhota fingerprint: milti julti images ka hash qareeb hota hai."""
    with Image.open(p) as im:
        px = list(im.convert("L").resize((size + 1, size)).tobytes())
    bits = []
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        bits += [1 if row[c] > row[c + 1] else 0 for c in range(size)]
    return int("".join(map(str, bits)), 2)

def make_groups(items):
    parent = list(range(len(items)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in itertools.combinations(range(len(items)), 2):
        if bin(items[i][1] ^ items[j][1]).count("1") <= NEAR_DUP_THRESHOLD:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(items[i][0])
    return list(groups.values())

random.seed(SEED)
rows, removed = [], 0

for cls in CLASSES:
    seen, unique = set(), []
    for p in sorted((SUBSET / cls).glob("*")):
        h = md5(p)
        if h in seen:
            removed += 1
            print("Exact duplicate removed:", p.name)
            continue
        seen.add(h)
        unique.append((p, dhash(p)))

    groups = make_groups(unique)
    random.shuffle(groups)
    groups.sort(key=len, reverse=True)

    n = len(unique)
    target = {s: r * n for s, r in RATIOS.items()}
    count = {s: 0 for s in RATIOS}
    for g in groups:
        s = max(RATIOS, key=lambda k: target[k] - count[k])
        count[s] += len(g)
        for p in g:
            rows.append({"path": p.as_posix(), "label": cls, "split": s})
    print(f"{cls}: unique={n}, groups={len(groups)}, split={count}")

df = pd.DataFrame(rows).sort_values(["split", "label", "path"]).reset_index(drop=True)
Path("outputs").mkdir(exist_ok=True)
Path("configs").mkdir(exist_ok=True)
df.to_csv("data/dataset_manifest.csv", index=False)

# class_map.json
class_map = {c: i for i, c in enumerate(CLASSES)}
json.dump(class_map, open("configs/class_map.json", "w"), indent=2)

# split summary
summary = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]]
summary.to_csv("outputs/split_summary.csv")
print("\n", summary, "\n")

# dataset fingerprint
lines = sorted(f"{sha256(Path(r.path))}:{r.label}" for r in df.itertuples())
fingerprint = hashlib.sha256("\n".join(lines).encode()).hexdigest()

# config.yaml
config = {
    "seed": SEED,
    "classes": CLASSES,
    "split_ratios": RATIOS,
    "near_dup_threshold": NEAR_DUP_THRESHOLD,
    "images_per_class_requested": 200,
    "dataset_url": "https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification",
    "dataset_license": "FILL_FROM_KAGGLE_PAGE",
    "dataset_fingerprint_sha256": fingerprint,
    "total_images": int(len(df)),
}
yaml.safe_dump(config, open("configs/config.yaml", "w"), sort_keys=False)

# plot 1: class distribution
summary.plot(kind="bar", figsize=(7, 4))
plt.title("Class distribution per split")
plt.ylabel("Images")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=120)
plt.close()

# plot 2: sample grid (train)
fig, axes = plt.subplots(len(CLASSES), 4, figsize=(10, 7))
train = df[df.split == "train"]
for r, cls in enumerate(CLASSES):
    paths = train[train.label == cls]["path"].head(4).tolist()
    for c in range(4):
        ax = axes[r][c]
        ax.axis("off")
        if c < len(paths):
            ax.imshow(Image.open(paths[c]).convert("RGB"))
        if c == 0:
            ax.set_title(cls, loc="left")
plt.tight_layout()
plt.savefig("outputs/sample_grid.png", dpi=120)
plt.close()

print("Exact duplicates removed:", removed)
print("Fingerprint:", fingerprint)
print("Done.")