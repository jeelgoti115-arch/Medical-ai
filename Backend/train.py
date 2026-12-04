from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    ARTIFACTS_DIR,
    CHEXPERT_LABELS,
    DATASET_DIR,
    DEFAULT_CHECKPOINT_PATH,
    TABULAR_INPUT_DIM,
)
from src.dataset import CheXpertMultimodalDataset
from src.model import MultimodalChestXrayNet


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    per_elem = criterion(logits, targets) * mask
    denom = mask.sum().clamp_min(1.0)
    return per_elem.sum() / denom


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float | None, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for images, tabular, targets, mask in loader:
        images = images.to(device)
        tabular = tabular.to(device)
        targets = targets.to(device)
        mask = mask.to(device)

        logits = model(images, tabular)
        loss = masked_bce_loss(logits, targets, mask)
        total_loss += float(loss.item())
        total_batches += 1

        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_masks.append(mask.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)

    per_class_auroc: dict[str, float] = {}
    for idx, label in enumerate(CHEXPERT_LABELS):
        valid_rows = masks_np[:, idx] > 0.5
        y_true = targets_np[valid_rows, idx]
        y_score = probs_np[valid_rows, idx]
        if len(y_true) > 1 and len(np.unique(y_true)) == 2:
            per_class_auroc[label] = round(float(roc_auc_score(y_true, y_score)), 4)

    mean_auroc = (
        round(float(np.mean(list(per_class_auroc.values()))), 4)
        if per_class_auroc
        else None
    )
    avg_loss = round(total_loss / max(1, total_batches), 4)
    return avg_loss, mean_auroc, per_class_auroc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train multimodal CheXpert (image + clinical metadata) model."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument(
        "--backbone",
        choices=["densenet121", "resnet18"],
        default="densenet121",
    )
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--uncertainty-policy",
        choices=["ignore", "zeros", "ones"],
        default="ignore",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | backbone: {args.backbone}")

    train_csv = args.dataset_dir / "train.csv"
    valid_csv = args.dataset_dir / "valid.csv"

    train_ds = CheXpertMultimodalDataset(
        csv_path=train_csv,
        dataset_dir=args.dataset_dir,
        is_train=True,
        uncertainty_policy=args.uncertainty_policy,
        max_samples=args.max_train_samples,
    )
    val_ds = CheXpertMultimodalDataset(
        csv_path=valid_csv,
        dataset_dir=args.dataset_dir,
        is_train=False,
        uncertainty_policy=args.uncertainty_policy,
        max_samples=args.max_val_samples,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = MultimodalChestXrayNet(
        backbone=args.backbone,
        num_classes=len(CHEXPERT_LABELS),
        tabular_dim=TABULAR_INPUT_DIM,
        pretrained=args.pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    last_summary: dict[str, object] = {}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        batches = 0

        for images, tabular, targets, mask in train_loader:
            images = images.to(device)
            tabular = tabular.to(device)
            targets = targets.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images, tabular)
            loss = masked_bce_loss(logits, targets, mask)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            batches += 1

        train_loss = round(running_loss / max(1, batches), 4)
        val_loss, mean_auroc, per_class_auroc = evaluate(model, val_loader, device)
        elapsed = round(time.time() - t0, 1)

        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"mean_val_auroc={mean_auroc}"
        )

        is_full_run = args.max_train_samples is None
        summary = {
            "trainedAt": datetime.now(timezone.utc).isoformat(),
            "backbone": args.backbone,
            "uncertaintyPolicy": args.uncertainty_policy,
            "epochsCompleted": epoch,
            "trainSamples": len(train_ds),
            "valSamples": len(val_ds),
            "isFullDatasetRun": is_full_run,
            "trainLoss": train_loss,
            "valLoss": val_loss,
            "meanValAuroc": mean_auroc,
            "perClassValAuroc": per_class_auroc,
        }
        last_summary = summary

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "backbone": args.backbone,
                "labels": CHEXPERT_LABELS,
                "tabular_dim": TABULAR_INPUT_DIM,
                "training_summary": summary,
            }
            torch.save(checkpoint, args.output)

    summary_path = args.output.parent / "training_summary.json"
    summary_path.write_text(json.dumps(last_summary, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {args.output}")
    print(f"Saved training summary to {summary_path}")


if __name__ == "__main__":
    main()
