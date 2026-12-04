"""The aircraft classifier: ResNet-18 (TODO 3) or, for the architecture comparison, ViT-B/16.

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 3 written by: Caleb Pucylowski]
"""
import torch.nn as nn
from torchvision import models


def build_model(num_classes, dropout=0.3, pretrained=True):
    """A ResNet-18 pretrained on ImageNet, with a new output layer for our 10 aircraft classes.

    Returns a model that maps a batch (B, 3, 224, 224) to logits (B, num_classes).
    """
    # ---------------------------------------------------------------- TODO 3
    # This is HW4 Part 2, Task 2 (transfer learning by fine-tuning):
    #   1. load ResNet-18: models.resnet18(weights="DEFAULT" if pretrained else None)
    #   2. replace model.fc with nn.Sequential(<dropout layer>, <linear layer>)
    #      - the linear layer takes model.fc.in_features inputs and outputs num_classes
    #      - nn.Dropout(dropout) before it is one of our regularizers
    #   3. do NOT freeze any parameters (full fine-tuning)
    #   4. return the model
    model = models.resnet18(weights="DEFAULT" if pretrained else None)
    input_size = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_size, num_classes))
    return model


# ======================================================================
# Provided below: a vision transformer for the architecture comparison.
# ======================================================================
def build_vit(num_classes, dropout=0.3, pretrained=True):
    """ViT-B/16 pretrained on ImageNet, new dropout + linear head, fully fine-tuned."""
    model = models.vit_b_16(weights="DEFAULT" if pretrained else None)
    model.heads = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.heads.head.in_features, num_classes))
    return model


def build_classifier(arch, num_classes, pretrained=True):
    if arch == "resnet18":
        return build_model(num_classes, pretrained=pretrained)
    if arch == "vit_b_16":
        return build_vit(num_classes, pretrained=pretrained)
    raise ValueError(f"unknown arch {arch}")
