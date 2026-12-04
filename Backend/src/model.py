from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from .config import CHEXPERT_LABELS, TABULAR_INPUT_DIM


class MultimodalChestXrayNet(nn.Module):
    """Late-fusion multimodal network combining a CNN vision encoder and tabular metadata MLP."""

    def __init__(
        self,
        backbone: str = "densenet121",
        num_classes: int = len(CHEXPERT_LABELS),
        tabular_dim: int = TABULAR_INPUT_DIM,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone

        if backbone == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = models.densenet121(weights=weights)
            self.vision_features = net.features
            self.vision_pool = nn.Sequential(nn.ReLU(inplace=False), nn.AdaptiveAvgPool2d((1, 1)))
            vision_dim = net.classifier.in_features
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
            vision_dim = net.fc.in_features
            self.gradcam_target_layer = self.vision_features[-1]
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'densenet121' or 'resnet18'.")

        self.tabular_encoder = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(vision_dim + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        feat_map = self.vision_features(image)
        pooled = self.vision_pool(feat_map).flatten(1)
        tab_emb = self.tabular_encoder(tabular)
        fused = torch.cat([pooled, tab_emb], dim=1)
        return self.fusion_head(fused)
