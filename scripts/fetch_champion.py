import sys, urllib.request
from pathlib import Path
sys.path.insert(0, ".")
from src.registry import load_manifest, sha256_file

m = load_manifest()
dest = Path(m["local_path"])
dest.parent.mkdir(exist_ok=True)

if dest.exists() and sha256_file(dest) == m["sha256"]:
    print("Champion already present and checksum OK:", m["version"])
else:
    print("Downloading champion from", m["model_url"])
    urllib.request.urlretrieve(m["model_url"], dest)
    if sha256_file(dest) != m["sha256"]:
        dest.unlink()
        sys.exit("Checksum mismatch: downloaded file is not the approved champion")
    print("Downloaded and verified:", m["version"])