import sys
sys.path.insert(0, ".")
import src   # TORCH_HOME set karta hai (torch se pehle)

import torch
from collections import Counter
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from src.dataset import get_loaders

loaders = get_loaders(batch_size=16)

for split, dl in loaders.items():
    labels = Counter()
    for x, y in dl:
        labels.update(y.tolist())
    print(split, "samples:", len(dl.dataset), "class counts:", dict(sorted(labels.items())))

x, y = next(iter(loaders["train"]))
print("train batch:", x.shape, y.shape, x.dtype)

# validation deterministic hai? (do dafa same batch milna chahiye)
a, _ = next(iter(loaders["val"]))
b, _ = next(iter(loaders["val"]))
print("val deterministic:", torch.equal(a, b))

# pretrained model load (weights E:\torch-cache me download hongi)
weights = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights)
print("model loaded, params:", sum(p.numel() for p in model.parameters()))
print("classifier:", model.classifier)