from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    AGE_MAX,
    AGE_MEAN,
    AGE_MIN,
    AGE_SCALE,
    CHEXPERT_LABELS,
    DATASET_DIR,
    PROJECTION_CATEGORIES,
    SEX_CATEGORIES,
    SPLITS_DIR,
    VIEW_CATEGORIES,
)

UNCERTAINTY_POLICY_ALIASES = {
    "ignore": "ignore",
    "u-ignore": "ignore",
    "u_ignore": "ignore",
    "zeros": "zeros",
    "u-zeros": "zeros",
    "u_zeros": "zeros",
    "ones": "ones",
    "u-ones": "ones",
    "u_ones": "ones",
}

UNCERTAINTY_DISPLAY_NAMES = {
    "ignore": "U-Ignore",
    "zeros": "U-Zeros",
    "ones": "U-Ones",
}


def normalize_uncertainty_policy(policy: str) -> str:
    key = str(policy).strip().lower()
    if key not in UNCERTAINTY_POLICY_ALIASES:
        raise ValueError(
            "uncertainty_policy must be one of: U-Ignore, U-Zeros, U-Ones "
            "(or ignore, zeros, ones)."
        )
    return UNCERTAINTY_POLICY_ALIASES[key]


def normalize_chexpert_path(raw_path: str) -> str:
    """Strip the 'CheXpert-v1.0-small/' prefix so paths resolve relative to Dataset/."""
    normalized = str(raw_path).replace("\\", "/").lstrip("/")
    prefix = "CheXpert-v1.0-small/"
    if normalized.startswith(prefix):
        normalized = normalized[len(prefix) :]
    return normalized


def extract_patient_id(normalized_path: str) -> str:
    """Extract patient identifier (e.g. 'patient00001') from a normalized CheXpert path."""
    series = pd.Series([normalized_path]).str.extract(r"(patient\d+)", expand=False)
    val = series.iloc[0]
    if pd.isna(val):
        raise ValueError(f"Could not extract patient ID from path: {normalized_path}")
    return str(val)


def standardize_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize Path, patient_id, Sex, Age (scaled + age_missing),
    Frontal/Lateral, and AP/PA columns.
    """
    out = df.copy()

    out["Path"] = out["Path"].astype(str).map(normalize_chexpert_path)
    out["patient_id"] = out["Path"].str.extract(r"(patient\d+)", expand=False)
    if out["patient_id"].isna().any():
        bad_count = int(out["patient_id"].isna().sum())
        raise ValueError(f"Failed to extract patient_id for {bad_count} rows.")

    sex_clean = out["Sex"].fillna("Unknown").astype(str).str.strip()
    out["Sex"] = sex_clean.where(sex_clean.isin(["Female", "Male"]), "Unknown")

    age_numeric = pd.to_numeric(out["Age"], errors="coerce")
    valid_age_mask = age_numeric.notna() & (age_numeric >= AGE_MIN) & (age_numeric <= AGE_MAX)
    out["Age"] = age_numeric.where(valid_age_mask, np.nan)
    out["age_missing"] = (~valid_age_mask).astype(np.int64)
    out["age_scaled"] = np.where(
        valid_age_mask,
        (age_numeric - AGE_MEAN) / AGE_SCALE,
        0.0,
    ).astype(np.float32)

    view_clean = out["Frontal/Lateral"].fillna("Unknown").astype(str).str.strip()
    out["Frontal/Lateral"] = view_clean.where(
        view_clean.isin(["Frontal", "Lateral"]), "Unknown"
    )

    proj_clean = out["AP/PA"].fillna("Not Applicable").astype(str).str.strip()
    proj_clean = proj_clean.where(proj_clean.isin(["AP", "PA"]), "Not Applicable")
    proj_clean = proj_clean.where(out["Frontal/Lateral"] != "Lateral", "Not Applicable")
    out["AP/PA"] = proj_clean

    return out


def build_target_and_mask_arrays(
    df: pd.DataFrame,
    uncertainty_policy: str = "zeros",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build float32 (targets, loss_mask) matrices of shape [N, 14].
    - NaN (blank / unmentioned in CheXpert reports) entries map to target = 0.0, loss_mask = 1.0.
    - Known 1.0 / 0.0 entries get loss_mask = 1.0.
    - Uncertain (-1.0) entries follow uncertainty_policy:
      * U-Ignore: loss_mask = 0.0
      * U-Zeros:  target = 0.0, loss_mask = 1.0
      * U-Ones:   target = 1.0, loss_mask = 1.0
    """
    policy = normalize_uncertainty_policy(uncertainty_policy)

    raw = df[CHEXPERT_LABELS].to_numpy(dtype=np.float32)
    targets = np.zeros_like(raw, dtype=np.float32)
    loss_mask = np.ones_like(raw, dtype=np.float32)

    known_pos = raw >= 0.5
    uncertain = raw == -1.0

    targets[known_pos] = 1.0

    if policy == "ignore":
        loss_mask[uncertain] = 0.0
    elif policy == "ones":
        targets[uncertain] = 1.0

    return targets, loss_mask


def summarize_targets_and_mask(
    df: pd.DataFrame,
    targets: np.ndarray,
    loss_mask: np.ndarray,
) -> dict[str, object]:
    raw = df[CHEXPERT_LABELS].to_numpy(dtype=np.float32)
    per_label: dict[str, dict[str, int]] = {}
    for idx, label in enumerate(CHEXPERT_LABELS):
        active = loss_mask[:, idx] > 0.5
        per_label[label] = {
            "positives": int((targets[active, idx] >= 0.5).sum()),
            "negatives": int((targets[active, idx] < 0.5).sum()),
            "maskedOut": int((~active).sum()),
            "rawUncertain": int((raw[:, idx] == -1.0).sum()),
            "rawMissing": int(np.isnan(raw[:, idx]).sum()),
        }

    total_cells = int(loss_mask.size)
    active_cells = int((loss_mask > 0.5).sum())
    return {
        "totalLabelCells": total_cells,
        "activeMaskedCells": active_cells,
        "maskedOutCells": total_cells - active_cells,
        "perLabel": per_label,
    }


def verify_paths_exist(
    df: pd.DataFrame,
    dataset_dir: Path,
    sample_size: int | None = None,
    seed: int = 42,
) -> tuple[int, int]:
    """Check how many normalized paths exist on disk under dataset_dir."""
    base = str(dataset_dir)
    if sample_size is not None and sample_size < len(df):
        paths = df["Path"].sample(n=sample_size, random_state=seed).tolist()
    else:
        paths = df["Path"].tolist()

    missing = 0
    for rel_path in paths:
        if not os.path.exists(os.path.join(base, rel_path)):
            missing += 1
    return missing, len(paths)


def prepare_datasets(
    dataset_dir: Path = DATASET_DIR,
    output_dir: Path = SPLITS_DIR,
    dev_ratio: float = 0.10,
    seed: int = 42,
    uncertainty_policy: str = "U-Zeros",
    verify_all_files: bool = False,
) -> dict[str, object]:
    policy = normalize_uncertainty_policy(uncertainty_policy)
    policy_label = UNCERTAINTY_DISPLAY_NAMES[policy]

    train_csv = dataset_dir / "train.csv"
    valid_csv = dataset_dir / "valid.csv"

    if not train_csv.exists() or not valid_csv.exists():
        raise FileNotFoundError(
            f"Expected train.csv and valid.csv inside {dataset_dir}."
        )

    raw_train = pd.read_csv(train_csv)
    raw_valid = pd.read_csv(valid_csv)

    train_clean = standardize_metadata(raw_train)
    valid_clean = standardize_metadata(raw_valid)

    # Drop rows with invalid/missing Age (e.g., Age == 0 becomes NaN during standardization)
    train_dropped_age = int(train_clean["Age"].isna().sum())
    valid_dropped_age = int(valid_clean["Age"].isna().sum())
    if train_dropped_age > 0:
        train_clean = train_clean.dropna(subset=["Age"]).reset_index(drop=True)
    if valid_dropped_age > 0:
        valid_clean = valid_clean.dropna(subset=["Age"]).reset_index(drop=True)

    # Anti-leakage check against benchmark validation split
    train_patients = set(train_clean["patient_id"])
    valid_patients = set(valid_clean["patient_id"])
    train_valid_overlap = len(train_patients & valid_patients)
    if train_valid_overlap != 0:
        raise RuntimeError(
            f"Patient leakage detected between train.csv and valid.csv: {train_valid_overlap} shared patients."
        )

    train_sample = None if verify_all_files else 500
    train_missing, train_checked = verify_paths_exist(
        train_clean, dataset_dir, sample_size=train_sample, seed=seed
    )
    valid_missing, valid_checked = verify_paths_exist(
        valid_clean, dataset_dir, sample_size=None, seed=seed
    )

    # Patient-grouped 90/10 split of train.csv
    splitter = GroupShuffleSplit(n_splits=1, test_size=dev_ratio, random_state=seed)
    train_idx, dev_idx = next(
        splitter.split(train_clean, groups=train_clean["patient_id"])
    )
    train_split = train_clean.iloc[train_idx].reset_index(drop=True)
    dev_split = train_clean.iloc[dev_idx].reset_index(drop=True)

    internal_overlap = len(set(train_split["patient_id"]) & set(dev_split["patient_id"]))
    if internal_overlap != 0:
        raise RuntimeError(
            f"Internal split leakage detected: {internal_overlap} shared patients."
        )

    meta_cols = [
        "Path",
        "patient_id",
        "Sex",
        "Age",
        "age_scaled",
        "age_missing",
        "Frontal/Lateral",
        "AP/PA",
    ]
    ordered_cols = meta_cols + CHEXPERT_LABELS
    train_split = train_split[ordered_cols]
    dev_split = dev_split[ordered_cols]
    valid_clean = valid_clean[ordered_cols]

    output_dir.mkdir(parents=True, exist_ok=True)
    train_split.to_csv(output_dir / "train_split.csv", index=False)
    dev_split.to_csv(output_dir / "dev_split.csv", index=False)
    valid_clean.to_csv(output_dir / "valid_clean.csv", index=False)

    # Build and persist targets + loss_mask tensors for each split
    train_targets, train_mask = build_target_and_mask_arrays(train_split, policy)
    dev_targets, dev_mask = build_target_and_mask_arrays(dev_split, policy)
    valid_targets, valid_mask = build_target_and_mask_arrays(valid_clean, policy)

    labels_arr = np.asarray(CHEXPERT_LABELS)
    policy_arr = np.asarray(policy_label)

    np.savez_compressed(
        output_dir / "train_targets_mask.npz",
        targets=train_targets,
        loss_mask=train_mask,
        labels=labels_arr,
        uncertainty_policy=policy_arr,
    )
    np.savez_compressed(
        output_dir / "dev_targets_mask.npz",
        targets=dev_targets,
        loss_mask=dev_mask,
        labels=labels_arr,
        uncertainty_policy=policy_arr,
    )
    np.savez_compressed(
        output_dir / "valid_targets_mask.npz",
        targets=valid_targets,
        loss_mask=valid_mask,
        labels=labels_arr,
        uncertainty_policy=policy_arr,
    )

    summary = {
        "datasetDir": str(dataset_dir),
        "outputDir": str(output_dir),
        "seed": seed,
        "devRatio": dev_ratio,
        "uncertaintyPolicy": policy_label,
        "categories": {
            "Sex": SEX_CATEGORIES,
            "Frontal/Lateral": VIEW_CATEGORIES,
            "AP/PA": PROJECTION_CATEGORIES,
        },
        "counts": {
            "trainDroppedInvalidAgeRows": train_dropped_age,
            "validDroppedInvalidAgeRows": valid_dropped_age,
            "trainSplitRows": int(len(train_split)),
            "trainSplitPatients": int(train_split["patient_id"].nunique()),
            "devSplitRows": int(len(dev_split)),
            "devSplitPatients": int(dev_split["patient_id"].nunique()),
            "validCleanRows": int(len(valid_clean)),
            "validCleanPatients": int(valid_clean["patient_id"].nunique()),
        },
        "leakageChecks": {
            "trainVsValidPatientOverlap": train_valid_overlap,
            "trainSplitVsDevSplitPatientOverlap": internal_overlap,
        },
        "missingImageFiles": {
            "trainCsvMissing": train_missing,
            "trainCsvChecked": train_checked,
            "validCsvMissing": valid_missing,
            "validCsvChecked": valid_checked,
        },
        "standardizedDistributions": {
            "trainSplitSex": train_split["Sex"].value_counts().to_dict(),
            "trainSplitView": train_split["Frontal/Lateral"].value_counts().to_dict(),
            "trainSplitProjection": train_split["AP/PA"].value_counts().to_dict(),
            "trainSplitAgeMissing": int(train_split["age_missing"].sum()),
            "devSplitSex": dev_split["Sex"].value_counts().to_dict(),
            "devSplitProjection": dev_split["AP/PA"].value_counts().to_dict(),
            "validCleanSex": valid_clean["Sex"].value_counts().to_dict(),
            "validCleanProjection": valid_clean["AP/PA"].value_counts().to_dict(),
        },
        "labelAndMaskStats": {
            "trainSplit": summarize_targets_and_mask(train_split, train_targets, train_mask),
            "devSplit": summarize_targets_and_mask(dev_split, dev_targets, dev_mask),
            "validClean": summarize_targets_and_mask(valid_clean, valid_targets, valid_mask),
        },
    }

    summary_path = output_dir / "prepare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean CheXpert metadata/paths, split by patient_id, and generate targets/loss_mask."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--dev-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--uncertainty-policy",
        default="U-Zeros",
        help="How to treat CheXpert -1.0 uncertain labels: U-Zeros, U-Ones, or U-Ignore.",
    )
    parser.add_argument(
        "--verify-all-files",
        action="store_true",
        help="Verify every train.csv image path exists on disk (defaults to 500-row sample + all valid.csv rows).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_datasets(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
        uncertainty_policy=args.uncertainty_policy,
        verify_all_files=args.verify_all_files,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
