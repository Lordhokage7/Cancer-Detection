"""Model architectures, parameter group helpers, and checkpoint utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet50_Weights


class CustomCNN(nn.Module):
    """4-block convolutional baseline for 96x96 histopathology patches."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._conv_block(3, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class ResNetClassifier(nn.Module):
    """ImageNet-pretrained ResNet (ResNet18 variants or ResNet50) for binary classification."""

    def __init__(
        self,
        arch: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.arch = arch.lower()
        if self.arch in ("resnet18", "resnet18_full", "resnet18_nomaxpool"):
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            if self.arch == "resnet18_nomaxpool":
                self.backbone.maxpool = nn.Identity()
        elif self.arch == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = models.resnet50(weights=weights)
        else:
            raise ValueError(
                f"Unsupported ResNet arch: {arch!r}. Use 'resnet18', 'resnet18_full', "
                "'resnet18_nomaxpool', or 'resnet50'."
            )

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Freeze all backbone layers except the classifier head (Stage 1)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_layer4_and_head(self) -> None:
        """Freeze early layers and unfreeze layer4 + classifier head (Stage 2)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_all(self) -> None:
        """Unfreeze all backbone layers and classifier head for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_stage2_param_groups(
        self, lr_layer4: float = 1e-4, lr_head: float = 1e-3
    ) -> list[dict[str, Any]]:
        """Return differential learning rate param groups for Stage 2 layer4+head fine-tuning."""
        return [
            {"params": self.backbone.layer4.parameters(), "lr": lr_layer4},
            {"params": self.backbone.fc.parameters(), "lr": lr_head},
        ]

    def get_full_param_groups(
        self,
        lr_early: float = 1e-5,
        lr_late: float = 5e-5,
        lr_head: float = 1e-3,
    ) -> list[dict[str, Any]]:
        """Return discriminative LR groups: stem+layer1-2 (1e-5), layer3-4 (5e-5), head (1e-3)."""
        early_params = (
            list(self.backbone.conv1.parameters())
            + list(self.backbone.bn1.parameters())
            + list(self.backbone.layer1.parameters())
            + list(self.backbone.layer2.parameters())
        )
        late_params = (
            list(self.backbone.layer3.parameters())
            + list(self.backbone.layer4.parameters())
        )
        head_params = list(self.backbone.fc.parameters())
        return [
            {"params": early_params, "lr": lr_early},
            {"params": late_params, "lr": lr_late},
            {"params": head_params, "lr": lr_head},
        ]


class ResNet18Classifier(ResNetClassifier):
    """ImageNet-pretrained ResNet18 binary classifier (low-resource default)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__(arch="resnet18", pretrained=pretrained, dropout=dropout)


class ResNet50Classifier(ResNetClassifier):
    """ImageNet-pretrained ResNet50 binary classifier."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__(arch="resnet50", pretrained=pretrained, dropout=dropout)


def build_model(
    model_name: str,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate CustomCNN or any supported ResNet variant."""
    name = model_name.lower()
    if name == "custom_cnn":
        return CustomCNN(dropout=dropout)
    if name in ("resnet18", "resnet18_full", "resnet18_nomaxpool", "resnet50"):
        return ResNetClassifier(arch=name, pretrained=pretrained, dropout=dropout)
    raise ValueError(
        f"Unknown model_name: {model_name!r}. Expected 'custom_cnn', 'resnet18', "
        "'resnet18_full', 'resnet18_nomaxpool', or 'resnet50'."
    )


def save_checkpoint(
    model: nn.Module,
    path: Path,
    model_name: str,
    image_size: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save model state dict and metadata cleanly to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_name": model_name,
        "image_size": image_size,
        "state_dict": model.state_dict(),
    }
    if extra is not None:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
    pretrained: bool = False,
    dropout: float = 0.3,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load model weights and metadata from a saved checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    ckpt_dropout = ckpt.get("dropout", dropout)
    model = build_model(model_name=model_name, pretrained=pretrained, dropout=ckpt_dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
