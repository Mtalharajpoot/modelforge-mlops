import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

ARCH = "mobilenet_v3_small"


def build_model(num_classes, pretrained=True):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def freeze_backbone(model):
    """Champion v1: backbone frozen, sirf classifier train hoga."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt