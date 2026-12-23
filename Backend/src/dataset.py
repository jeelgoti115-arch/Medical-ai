from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    AGE_MAX,
    AGE_MEAN,
    AGE_MIN,
    AGE_SCALE,
    DATASET_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECTION_CATEGORIES,
    SEX_CATEGORIES,
    TABULAR_INPUT_DIM,
    VIEW_CATEGORIES,
)
from src.prepare_data import (
    build_target_and_mask_arrays,
    normalize_chexpert_path,
    normalize_uncertainty_policy,
    standardize_metadata,
)


def build_image_transforms(is_train: bool = False) -> transforms.Compose:
    """Build deterministic or augmented 224x224 RGB image transforms."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    IMAGE_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)
                ),
                transforms.RandomAffine(
                    degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)
                ),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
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


def encode_tabular_metadata(
    age: float | int | None = None,
    sex: str | None = None,
    view_position: str | None = None,
    projection: str | None = None,
) -> torch.Tensor:
    """
    Encode non-identifying clinical metadata into an 11-dim float32 vector:
    [age_scaled, age_missing, sex_one_hot(3), view_one_hot(3), projection_one_hot(3)].
    """
    vector = np.zeros(TABULAR_INPUT_DIM, dtype=np.float32)

    if age is not None and not pd.isna(age):
        try:
            age_val = float(age)
            if AGE_MIN <= age_val <= AGE_MAX:
                vector[0] = (age_val - AGE_MEAN) / AGE_SCALE
                vector[1] = 0.0
            else:
                vector[1] = 1.0
        except (TypeError, ValueError):
            vector[1] = 1.0
    else:
        vector[1] = 1.0

    sex_clean = str(sex).strip() if sex is not None and not pd.isna(sex) else "Unknown"
    sex_idx = SEX_CATEGORIES.index(sex_clean) if sex_clean in SEX_CATEGORIES else SEX_CATEGORIES.index("Unknown")
    vector[2 + sex_idx] = 1.0

    view_clean = str(view_position).strip() if view_position is not None and not pd.isna(view_position) else "Unknown"
    view_idx = VIEW_CATEGORIES.index(view_clean) if view_clean in VIEW_CATEGORIES else VIEW_CATEGORIES.index("Unknown")
    offset_view = 2 + len(SEX_CATEGORIES)
    vector[offset_view + view_idx] = 1.0

    if view_clean == "Lateral":
        proj_clean = "Not Applicable"
    else:
        proj_clean = str(projection).strip() if projection is not None and not pd.isna(projection) else "Not Applicable"
        if proj_clean not in PROJECTION_CATEGORIES:
            proj_clean = "Not Applicable"

    proj_idx = PROJECTION_CATEGORIES.index(proj_clean)
    offset_proj = offset_view + len(VIEW_CATEGORIES)
    vector[offset_proj + proj_idx] = 1.0

    return torch.from_numpy(vector)


def encode_tabular_dataframe(df: pd.DataFrame) -> np.ndarray:
    """Vectorized 11-dim float32 encoding across all rows of a standardized DataFrame."""
    required_cols = {"age_scaled", "age_missing", "Sex", "Frontal/Lateral", "AP/PA"}
    work = df if required_cols.issubset(df.columns) else standardize_metadata(df)

    n = len(work)
    matrix = np.zeros((n, TABULAR_INPUT_DIM), dtype=np.float32)

    matrix[:, 0] = work["age_scaled"].to_numpy(dtype=np.float32)
    matrix[:, 1] = work["age_missing"].to_numpy(dtype=np.float32)

    offset_sex = 2
    sex_vals = work["Sex"].to_numpy()
    for i, cat in enumerate(SEX_CATEGORIES):
        matrix[sex_vals == cat, offset_sex + i] = 1.0

    offset_view = offset_sex + len(SEX_CATEGORIES)
    view_vals = work["Frontal/Lateral"].to_numpy()
    for i, cat in enumerate(VIEW_CATEGORIES):
        matrix[view_vals == cat, offset_view + i] = 1.0

    offset_proj = offset_view + len(VIEW_CATEGORIES)
    proj_vals = work["AP/PA"].to_numpy()
    for i, cat in enumerate(PROJECTION_CATEGORIES):
        matrix[proj_vals == cat, offset_proj + i] = 1.0

    return matrix


class CheXpertMultimodalDataset(Dataset):
    """
    PyTorch Dataset returning:
      (image_tensor[3, 224, 224], tabular_tensor[11], targets_tensor[14], mask_tensor[14])
    """

    def __init__(
        self,
        csv_path: Path,
        dataset_dir: Path = DATASET_DIR,
        is_train: bool = False,
        uncertainty_policy: str = "U-Zeros",
        targets_npz_path: Path | None = None,
        max_samples: int | None = None,
        seed: int = 42,
        drop_invalid_age: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.transform = build_image_transforms(is_train=is_train)
        self.uncertainty_policy = normalize_uncertainty_policy(uncertainty_policy)

        df = pd.read_csv(csv_path)
        has_standardized = {
            "age_scaled",
            "age_missing",
            "Sex",
            "Frontal/Lateral",
            "AP/PA",
        }.issubset(df.columns)

        if not has_standardized:
            df = standardize_metadata(df)

        if drop_invalid_age and df["Age"].isna().any():
            df = df.dropna(subset=["Age"]).reset_index(drop=True)
            has_standardized = False

        use_npz = False
        if (
            has_standardized
            and targets_npz_path is not None
            and Path(targets_npz_path).exists()
        ):
            npz = np.load(targets_npz_path)
            npz_policy = (
                normalize_uncertainty_policy(str(npz["uncertainty_policy"].item()))
                if "uncertainty_policy" in npz
                else None
            )
            if npz_policy == self.uncertainty_policy and len(npz["targets"]) == len(df):
                targets_np = npz["targets"].astype(np.float32)
                mask_np = npz["loss_mask"].astype(np.float32)
                use_npz = True

        if not use_npz:
            targets_np, mask_np = build_target_and_mask_arrays(
                df, uncertainty_policy=self.uncertainty_policy
            )

        if max_samples is not None and max_samples < len(df):
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(len(df), size=max_samples, replace=False))
            df = df.iloc[indices].reset_index(drop=True)
            targets_np = targets_np[indices]
            mask_np = mask_np[indices]

        base = str(self.dataset_dir)
        rel_paths = [normalize_chexpert_path(p) for p in df["Path"].tolist()]
        self.image_paths = [os.path.join(base, p) for p in rel_paths]
        self.tabular_matrix = encode_tabular_dataframe(df)
        self.targets_matrix = targets_np
        self.mask_matrix = mask_np

        if not self.image_paths:
            raise RuntimeError(f"No records loaded from {csv_path}.")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as img:
            rgb_img = img.convert("RGB")
            image_tensor = self.transform(rgb_img)

        tabular_tensor = torch.from_numpy(self.tabular_matrix[idx])
        targets_tensor = torch.from_numpy(self.targets_matrix[idx])
        mask_tensor = torch.from_numpy(self.mask_matrix[idx])
        return image_tensor, tabular_tensor, targets_tensor, mask_tensor
