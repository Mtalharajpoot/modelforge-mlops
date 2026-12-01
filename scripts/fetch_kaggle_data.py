import subprocess, sys, shutil
from pathlib import Path

SLUG = "asdasdasasdas/garbage-classification"
RAW = Path("data/raw")
TARGET = RAW / "Garbage classification" / "Garbage classification"
NEEDED = {"paper", "plastic", "metal"}

RAW.mkdir(parents=True, exist_ok=True)
if all((TARGET / c).is_dir() for c in NEEDED):
    print("Dataset already present:", TARGET)
    sys.exit(0)

subprocess.run(["kaggle", "datasets", "download", "-d", SLUG,
                "-p", str(RAW), "--unzip"], check=True)

# class folders kahin bhi hon, dhoond kar expected jagah par rakho
found = None
for d in RAW.rglob("*"):
    if d.is_dir() and all((d / c).is_dir() for c in NEEDED):
        found = d
        break
if found is None:
    sys.exit("Class folders (paper/plastic/metal) not found after download")
if found.resolve() != TARGET.resolve():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(found, TARGET, dirs_exist_ok=True)

for c in sorted(NEEDED):
    print(c, len(list((TARGET / c).glob("*"))))