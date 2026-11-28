import json
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from src.preprocessing import train_transform, eval_transform


class ImageManifestDataset(Dataset):
    def __init__(self, split, transform,
                 manifest="data/dataset_manifest.csv",
                 class_map_path="configs/class_map.json"):
        df = pd.read_csv(manifest)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.class_map = json.load(open(class_map_path))
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), self.class_map[row["label"]]


def get_loaders(batch_size=16, seed=42):
    g = torch.Generator().manual_seed(seed)
    train = ImageManifestDataset("train", train_transform)
    val = ImageManifestDataset("val", eval_transform)
    test = ImageManifestDataset("test", eval_transform)
    return {
        "train": DataLoader(train, batch_size=batch_size, shuffle=True, generator=g, num_workers=0),
        "val": DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0),
    }