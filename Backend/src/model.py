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
    (DenseNet-121 or ResNet-18) with a 2-layer tabular metadata MLP.
    """

    def __init__(
        self,
        backbone: str = "densenet121",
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

        if backbone == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = models.densenet121(weights=weights)
            self.vision_features = net.features
            self.vision_pool = nn.Sequential(
                nn.ReLU(inplace=False),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.vision_dim = net.classifier.in_features  # 1024
            self.gradcam_target_layer = self.vision_features.denseblock4
        elif backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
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
            self.vision_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.vision_dim = net.fc.in_features  # 512
            self.gradcam_target_layer = self.vision_features[-1]
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Choose 'densenet121' or 'resnet18'."
            )

        if self.mode == "multimodal":
            self.tabular_encoder = nn.Sequential(
                nn.Linear(tabular_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            fusion_in_dim = self.vision_dim + 64  # 1088 (DenseNet-121) or 576 (ResNet-18)
        else:
            self.tabular_encoder = None
            fusion_in_dim = self.vision_dim

        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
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
