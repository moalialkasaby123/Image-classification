"""
Step 3B -- Transfer Learning with MobileNetV2 (PyTorch).

Loads pretrained MobileNetV2, replaces the classifier head,
and provides a function to unfreeze top layers for fine-tuning.
"""

import torch.nn as nn
from torchvision import models
from config import NUM_CLASSES


def build_transfer_model(num_classes=NUM_CLASSES):
    """Build MobileNetV2 with a custom classifier head (base frozen)."""
    base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze all base layers
    for param in base.parameters():
        param.requires_grad = False

    # Replace classifier head
    base.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(base.last_channel, 256),
        nn.ReLU(),
        nn.Linear(256, num_classes),
    )

    return base


def unfreeze_for_fine_tuning(model, unfreeze_from=14):
    """Unfreeze the last few feature blocks for fine-tuning."""
    for i, child in enumerate(model.features):
        if i >= unfreeze_from:
            for param in child.parameters():
                param.requires_grad = True
    return model


if __name__ == "__main__":
    import torch
    model = build_transfer_model()
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    dummy = torch.randn(1, 3, 150, 150)
    print("Output shape:", model(dummy).shape)
