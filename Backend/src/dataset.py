from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .config import (
    CHEXPERT_LABELS,
    DATASET_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECTION_CATEGORIES,
    SEX_CATEGORIES,
    TABULAR_INPUT_DIM,
    VIEW_CATEGORIES,
)


def resolve_image_path(csv_path_value: str, dataset_dir: Path = DATASET_DIR) -> Path:
    """Resolve CheXpert CSV Path entries like 'CheXpert-v1.0-small/train/...' to Dataset/train/..."""
    normalized = str(csv_path_value).replace("\\", "/").lstrip("/")
    if normalized.startswith("CheXpert-v1.0-small/"):
        normalized = normalized[len("CheXpert-v1.0-small/") :]
    return dataset_dir / normalized


def encode_tabular_metadata(
    age: float | int | None = None,
    sex: str | None = None,
    view_position: str | None = None,
    projection: str | None = None,
) -> torch.Tensor:
    """Encode non-identifying clinical metadata into a fixed 11-dim float32 tensor."""
    vector = np.zeros(TABULAR_INPUT_DIM, dtype=np.float32)

    if age is not None and not pd.isna(age):
        try:
            age_val = float(age)
            if 0.0 <= age_val <= 120.0:
                vector[0] = (age_val - 60.0) / 20.0
                vector[1] = 0.0
            else:
                vector[1] = 1.0
        except (TypeError, ValueError):
            vector[1] = 1.0
    else:
        vector[1] = 1.0

    def _one_hot(value: str | None, categories: list[str], offset: int) -> None:
        cleaned = str(value).strip() if value is not None and not pd.isna(value) else ""
        idx = categories.index(cleaned) if cleaned in categories else categories.index("Unknown")
        vector[offset + idx] = 1.0

    offset_sex = 2
    offset_view = offset_sex + len(SEX_CATEGORIES)
    offset_proj = offset_view + len(VIEW_CATEGORIES)

    _one_hot(sex, SEX_CATEGORIES, offset_sex)
    _one_hot(view_position, VIEW_CATEGORIES, offset_view)
    # Lateral views in CheXpert do not have AP/PA projections
    effective_proj = None if str(view_position).strip() == "Lateral" else projection
    _one_hot(effective_proj, PROJECTION_CATEGORIES, offset_proj)

    return torch.from_numpy(vector)


def build_image_transforms(is_train: bool = False) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=7),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class CheXpertMultimodalDataset(Dataset):
    """PyTorch Dataset pairing chest radiograph images with CheXpert tabular metadata."""

    def __init__(
        self,
        csv_path: Path,
        dataset_dir: Path = DATASET_DIR,
        is_train: bool = False,
        uncertainty_policy: str = "ignore",
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        if uncertainty_policy not in {"ignore", "zeros", "ones"}:
            raise ValueError("uncertainty_policy must be 'ignore', 'zeros', or 'ones'.")

        self.dataset_dir = Path(dataset_dir)
        self.transform = build_image_transforms(is_train=is_train)
        self.uncertainty_policy = uncertainty_policy

        df = pd.read_csv(csv_path)
        if max_samples is not None and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

        # Fast vectorized extraction of targets and metadata across up to 223k rows
        paths = df["Path"].tolist()
        ages = df["Age"].tolist() if "Age" in df.columns else [None] * len(df)
        sexes = df["Sex"].tolist() if "Sex" in df.columns else [None] * len(df)
        views = df["Frontal/Lateral"].tolist() if "Frontal/Lateral" in df.columns else [None] * len(df)
        projections = df["AP/PA"].tolist() if "AP/PA" in df.columns else [None] * len(df)
        label_matrix = df[CHEXPERT_LABELS].to_numpy(dtype=np.float32)

        self.records: list[dict[str, Any]] = []
        for idx, rel_path in enumerate(paths):
            img_path = resolve_image_path(rel_path, self.dataset_dir)
            if max_samples is not None and not img_path.exists():
                continue

            row_vals = label_matrix[idx]
            targets = np.zeros(len(CHEXPERT_LABELS), dtype=np.float32)
            mask = np.zeros(len(CHEXPERT_LABELS), dtype=np.float32)

            for i, fval in enumerate(row_vals):
                if np.isnan(fval):
                    continue
                if fval == -1.0:
                    if uncertainty_policy == "ignore":
                        continue
                    targets[i] = 1.0 if uncertainty_policy == "ones" else 0.0
                    mask[i] = 1.0
                else:
                    targets[i] = 1.0 if fval >= 0.5 else 0.0
                    mask[i] = 1.0

            tabular = encode_tabular_metadata(
                age=ages[idx],
                sex=sexes[idx],
                view_position=views[idx],
                projection=projections[idx],
            )

            self.records.append(
                {
                    "image_path": img_path,
                    "tabular": tabular,
                    "targets": torch.from_numpy(targets),
                    "mask": torch.from_numpy(mask),
                }
            )

        if not self.records:
            raise RuntimeError(f"No valid image records found from {csv_path}.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        with Image.open(rec["image_path"]) as img:
            rgb_img = img.convert("RGB")
            image_tensor = self.transform(rgb_img)
        return image_tensor, rec["tabular"], rec["targets"], rec["mask"]
