from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn
from torchvision import models

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import CHEXPERT_LABELS, TABULAR_INPUT_DIM


class MultimodalChestXrayNet(nn.Module):
    """
    Late-fusion multimodal network combining a chest radiograph CNN backbone
    (ResNet-50, ResNet-18, or DenseNet-121) with a 2-layer tabular metadata MLP.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = len(CHEXPERT_LABELS),
        tabular_dim: int = TABULAR_INPUT_DIM,
        pretrained: bool = False,
        mode: str = "multimodal",
    ) -> None:
        super().__init__()
        if mode not in {"multimodal", "image_only"}:
            raise ValueError("mode must be 'multimodal' or 'image_only'.")

        self.backbone_name = backbone
        self.mode = mode
        self.num_classes = num_classes
        self.tabular_dim = tabular_dim

        backbone_builders = {
            "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
            "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
            "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT),
        }
        if backbone not in backbone_builders:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Choose 'resnet50', 'resnet18', or 'densenet121'."
            )

        builder, default_weights = backbone_builders[backbone]
        weights = default_weights if pretrained else None
        net = builder(weights=weights)
        if backbone == "densenet121":
            self.vision_features = nn.Sequential(
                net.features,
                nn.ReLU(inplace=True),
            )
            self.vision_dim = net.classifier.in_features  # 1024
        else:
            self.vision_features = nn.Sequential(
                net.conv1,
                net.bn1,
                net.relu,
                net.maxpool,
                net.layer1,
                net.layer2,
                net.layer3,
                net.layer4,
            )
            self.vision_dim = net.fc.in_features  # 2048 (ResNet-50) or 512 (ResNet-18)
        self.vision_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.gradcam_target_layer = self.vision_features[-1]

        if self.mode == "multimodal":
            self.tabular_encoder = nn.Sequential(
                nn.Linear(tabular_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            fusion_in_dim = self.vision_dim + 64  # 2112 (ResNet-50) or 576 (ResNet-18)
        else:
            self.tabular_encoder = None
            fusion_in_dim = self.vision_dim

        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(
        self,
        image: torch.Tensor,
        tabular: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat_map = self.vision_features(image)
        vision_emb = self.vision_pool(feat_map).flatten(1)

        if self.mode == "multimodal":
            if tabular is None:
                raise ValueError("tabular tensor is required when mode='multimodal'.")
            tab_emb = self.tabular_encoder(tabular)
            fused = torch.cat([vision_emb, tab_emb], dim=1)
        else:
            fused = vision_emb

        return self.fusion_head(fused)

    @torch.no_grad()
    def predict_scores(
        self,
        image: torch.Tensor,
        tabular: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return uncalibrated model scores in [0, 1] via Sigmoid."""
        self.eval()
        logits = self.forward(image, tabular)
        return torch.sigmoid(logits)
