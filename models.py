"""
models/models.py
تعريف الموديلين:
1- SimpleCNN
2- ResNet18 Transfer Learning
"""

import torch.nn as nn
from torchvision import models

NUM_CLASSES = 3


# ═══════════════════════════════════════════════════════════════
# Simple CNN
# ═══════════════════════════════════════════════════════════════
class SimpleCNN(nn.Module):
    """
    Convolutional Neural Network built from scratch.
    Suitable as a lightweight baseline model.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.4,
    ):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),

            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x

    @property
    def name(self):
        return "SimpleCNN"


# ═══════════════════════════════════════════════════════════════
# ResNet18 Transfer Learning
# ═══════════════════════════════════════════════════════════════
class ResNet18Transfer(nn.Module):
    """
    Pretrained ResNet18 fine-tuned for satellite image classification.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        unfreeze_layers: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()

        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Freeze all layers first
        for param in backbone.parameters():
            param.requires_grad = False

        # Unfreeze last residual blocks
        residual_layers = [
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        ]

        for layer in residual_layers[-unfreeze_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        # Replace classifier head
        in_features = backbone.fc.in_features

        backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        for param in backbone.fc.parameters():
            param.requires_grad = True

        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)

    @property
    def name(self):
        return "ResNet18"


# ═══════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════
def count_params(model: nn.Module):
    """
    Count total, trainable, and frozen parameters.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def build_model(name: str, **kwargs):
    """
    Factory function for model creation.
    """
    name = name.lower()

    if name in ("simplecnn", "cnn"):
        return SimpleCNN(**kwargs)

    if name in ("resnet18", "resnet"):
        return ResNet18Transfer(**kwargs)

    raise ValueError(f"Unknown model: {name}")