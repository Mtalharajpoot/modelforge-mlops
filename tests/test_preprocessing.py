import torch
from PIL import Image
from src.preprocessing import eval_transform, IMG_SIZE


def test_eval_transform_shape():
    img = Image.new("RGB", (500, 300), (120, 60, 30))
    assert eval_transform(img).shape == (3, IMG_SIZE, IMG_SIZE)


def test_eval_transform_deterministic():
    img = Image.new("RGB", (321, 257), (10, 200, 90))
    assert torch.equal(eval_transform(img), eval_transform(img))