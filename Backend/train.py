from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
import torch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import (
    ARTIFACTS_DIR,
    CHEXPERT5_LABELS,
    CHEXPERT_LABELS,
    DATASET_DIR,
    DEFAULT_CHECKPOINT_PATH,
    SPLITS_DIR,
    TABULAR_INPUT_DIM,
)
from src.dataset import CheXpertMultimodalDataset
from src.model import MultimodalChestXrayNet
from src.prepare_data import normalize_uncertainty_policy

# Default training configuration (used directly when running `python train.py` with no flags)
DEFAULT_MODE = "multimodal"
DEFAULT_BACKBONE = "resnet50"
DEFAULT_EPOCHS = 1
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 3e-4
DEFAULT_UNCERTAINTY_POLICY = "U-Ignore"
DEFAULT_USE_POS_WEIGHT = True
DEFAULT_POS_WEIGHT_MAX = 10.0
DEFAULT_SEED = 42
DEFAULT_NUM_WORKERS = 0 if os.name == "nt" else 8
DEFAULT_VERBOSE = 1


def _render_progress_bar(
    prefix: str,
    step: int,
    total: int,
    loss_val: float,
    accuracy_val: float | None,
    elapsed: float,
    width: int = 24,
) -> None:
    ratio = min(1.0, step / max(1, total))
    filled = int(round(width * ratio))
    bar = "=" * filled + ("." * (width - filled))
    pct = ratio * 100.0
    eta = (elapsed / step) * (total - step) if step > 0 and total > step else 0.0
    accuracy = f"{accuracy_val:.4f}" if accuracy_val is not None else "n/a"
    msg = (
        f"\r{prefix} [{bar}] {step}/{total} ({pct:5.1f}%) | "
        f"loss={loss_val:.4f} | accuracy={accuracy} | "
        f"elapsed={elapsed:.1f}s | eta={eta:.1f}s"
    )
    sys.stdout.write(msg)
    sys.stdout.flush()


def _masked_accuracy_counts(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    observed = mask > 0.5
    correct = ((probabilities >= 0.5) == (targets >= 0.5)) & observed
    return correct.sum(), observed.sum()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_clamped_pos_weight(
    dataset: CheXpertMultimodalDataset,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Compute per-class pos_weight from active (mask == 1) training labels, clamped to [1, max_weight]."""
    targets = dataset.targets_matrix
    mask = dataset.mask_matrix > 0.5
    weights = np.ones(len(CHEXPERT_LABELS), dtype=np.float32)

    for idx in range(len(CHEXPERT_LABELS)):
        active = mask[:, idx]
        if not np.any(active):
            continue
        pos_count = float((targets[active, idx] >= 0.5).sum())
        neg_count = float((targets[active, idx] < 0.5).sum())
        if pos_count > 0.0 and neg_count > 0.0:
            weights[idx] = float(np.clip(neg_count / pos_count, 1.0, max_weight))

    return torch.from_numpy(weights)


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    per_elem = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    masked = per_elem * mask
    denom = mask.sum().clamp_min(1.0)
    return masked.sum() / denom


@torch.no_grad()
def evaluate(
    model: MultimodalChestXrayNet,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    pos_weight: torch.Tensor | None = None,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for images, tabular, targets, mask in loader:
        images = images.to(device)
        tabular_in = tabular.to(device) if mode == "multimodal" else None
        targets = targets.to(device)
        mask = mask.to(device)

        logits = model(images, tabular_in)
        loss = masked_bce_loss(logits, targets, mask, pos_weight=pos_weight)
        total_loss += float(loss.item())
        total_batches += 1

        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_masks.append(mask.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)
    correct_predictions, observed_labels = _masked_accuracy_counts(
        torch.from_numpy(probs_np),
        torch.from_numpy(targets_np),
        torch.from_numpy(masks_np),
    )
    accuracy = (
        round(float(correct_predictions / observed_labels), 4)
        if observed_labels.item() > 0
        else None
    )

    per_class: dict[str, dict[str, float | int | None]] = {}
    auroc_values: list[float] = []
    auprc_values: list[float] = []
    chexpert5_auroc_values: list[float] = []

    for idx, label in enumerate(CHEXPERT_LABELS):
        active = masks_np[:, idx] > 0.5
        y_true = targets_np[active, idx]
        y_score = probs_np[active, idx]
        positives = int((y_true >= 0.5).sum()) if len(y_true) > 0 else 0
        negatives = int((y_true < 0.5).sum()) if len(y_true) > 0 else 0

        if len(y_true) > 1 and positives > 0 and negatives > 0:
            auroc = round(float(roc_auc_score(y_true, y_score)), 4)
            auprc = round(float(average_precision_score(y_true, y_score)), 4)
            auroc_values.append(auroc)
            auprc_values.append(auprc)
            if label in CHEXPERT5_LABELS:
                chexpert5_auroc_values.append(auroc)
        else:
            auroc = None
            auprc = None

        per_class[label] = {
            "auroc": auroc,
            "auprc": auprc,
            "positives": positives,
            "negatives": negatives,
        }

    return {
        "loss": round(total_loss / max(1, total_batches), 4),
        "accuracy": accuracy,
        "macroAuroc": round(float(np.mean(auroc_values)), 4) if auroc_values else None,
        "macroAuprc": round(float(np.mean(auprc_values)), 4) if auprc_values else None,
        "chexpert5Auroc": (
            round(float(np.mean(chexpert5_auroc_values)), 4)
            if chexpert5_auroc_values
            else None
        ),
        "evaluableClasses": len(auroc_values),
        "perClass": per_class,
    }


def build_datasets(args: argparse.Namespace) -> tuple[
    CheXpertMultimodalDataset,
    CheXpertMultimodalDataset,
    CheXpertMultimodalDataset,
]:
    policy = normalize_uncertainty_policy(args.uncertainty_policy)
    use_npz = policy == "ignore"

    train_csv = args.splits_dir / "train_split.csv"
    dev_csv = args.splits_dir / "dev_split.csv"
    valid_csv = args.splits_dir / "valid_clean.csv"

    if not train_csv.exists() or not dev_csv.exists() or not valid_csv.exists():
        raise FileNotFoundError(
            f"Prepared splits not found in {args.splits_dir}. Run Backend/src/prepare_data.py first."
        )

    train_ds = CheXpertMultimodalDataset(
        csv_path=train_csv,
        dataset_dir=args.dataset_dir,
        is_train=True,
        uncertainty_policy=policy,
        targets_npz_path=(args.splits_dir / "train_targets_mask.npz") if use_npz else None,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    dev_ds = CheXpertMultimodalDataset(
        csv_path=dev_csv,
        dataset_dir=args.dataset_dir,
        is_train=False,
        uncertainty_policy=policy,
        targets_npz_path=(args.splits_dir / "dev_targets_mask.npz") if use_npz else None,
        max_samples=args.max_val_samples,
        seed=args.seed,
    )
    valid_ds = CheXpertMultimodalDataset(
        csv_path=valid_csv,
        dataset_dir=args.dataset_dir,
        is_train=False,
        uncertainty_policy=policy,
        targets_npz_path=(args.splits_dir / "valid_targets_mask.npz") if use_npz else None,
        max_samples=None,
        seed=args.seed,
    )
    return train_ds, dev_ds, valid_ds


def train_single_run(
    args: argparse.Namespace,
    mode: str,
    output_checkpoint: Path,
    summary_path: Path,
    train_ds: CheXpertMultimodalDataset,
    dev_ds: CheXpertMultimodalDataset,
    valid_ds: CheXpertMultimodalDataset,
) -> dict[str, object]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    pos_weight = (
        compute_clamped_pos_weight(train_ds, max_weight=args.pos_weight_max).to(device)
        if args.use_pos_weight
        else None
    )

    model = MultimodalChestXrayNet(
        backbone=args.backbone,
        num_classes=len(CHEXPERT_LABELS),
        tabular_dim=TABULAR_INPUT_DIM,
        pretrained=args.pretrained,
        mode=mode,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -float("inf")
    best_summary: dict[str, object] = {}

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    total_batches = len(train_loader)
    if args.verbose >= 1:
        print(
            f"[{mode}] Starting training | device={device} | backbone={args.backbone} | "
            f"epochs={args.epochs} | batch_size={args.batch_size} | "
            f"train_samples={len(train_ds)} ({total_batches} batches/epoch) | "
            f"dev_samples={len(dev_ds)} | valid_samples={len(valid_ds)} | "
            f"pos_weight={args.use_pos_weight}",
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        batches = 0
        train_correct = torch.zeros((), dtype=torch.int64, device=device)
        train_observed = torch.zeros((), dtype=torch.int64, device=device)
        log_interval = max(1, total_batches // 40)

        for batch_idx, (images, tabular, targets, mask) in enumerate(train_loader, start=1):
            images = images.to(device)
            tabular_in = tabular.to(device) if mode == "multimodal" else None
            targets = targets.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images, tabular_in)
                loss = masked_bce_loss(logits, targets, mask, pos_weight=pos_weight)

            batch_correct, batch_observed = _masked_accuracy_counts(
                torch.sigmoid(logits.detach()),
                targets,
                mask,
            )
            train_correct += batch_correct
            train_observed += batch_observed

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            batches += 1

            if args.verbose >= 1 and (
                batch_idx == 1 or batch_idx % log_interval == 0 or batch_idx == total_batches
            ):
                train_accuracy = (
                    float(train_correct / train_observed)
                    if train_observed.item() > 0
                    else None
                )
                _render_progress_bar(
                    prefix=f"[{mode}] Epoch {epoch}/{args.epochs}",
                    step=batch_idx,
                    total=total_batches,
                    loss_val=running_loss / batches,
                    accuracy_val=train_accuracy,
                    elapsed=time.time() - t0,
                )

        if args.verbose >= 1:
            sys.stdout.write("\n")
            sys.stdout.flush()

        scheduler.step()
        train_loss = round(running_loss / max(1, batches), 4)
        train_accuracy = (
            round(float(train_correct / train_observed), 4)
            if train_observed.item() > 0
            else None
        )

        if args.verbose >= 1:
            print(f"[{mode}] Epoch {epoch}/{args.epochs} evaluating dev & valid...", flush=True)

        dev_metrics = evaluate(model, dev_loader, device, mode=mode, pos_weight=pos_weight)
        valid_metrics = evaluate(model, valid_loader, device, mode=mode, pos_weight=pos_weight)
        elapsed = round(time.time() - t0, 1)

        print(
            f"[{mode}] Epoch {epoch}/{args.epochs} completed ({elapsed}s) | "
            f"train_loss={train_loss:.4f} | train_accuracy={train_accuracy} | "
            f"dev_loss={dev_metrics['loss']:.4f} | dev_accuracy={dev_metrics['accuracy']} | "
            f"dev_auroc={dev_metrics['macroAuroc']} | dev_auprc={dev_metrics['macroAuprc']} | "
            f"valid_accuracy={valid_metrics['accuracy']} | "
            f"valid_chex5_auroc={valid_metrics['chexpert5Auroc']}",
            flush=True,
        )

        # Rank checkpoints by dev macro AUROC if available, otherwise negative dev loss
        selection_score = (
            float(dev_metrics["macroAuroc"])
            if dev_metrics["macroAuroc"] is not None
            else -float(dev_metrics["loss"])
        )

        summary = {
            "trainedAt": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "mode": mode,
            "backbone": args.backbone,
            "pretrained": args.pretrained,
            "uncertaintyPolicy": args.uncertainty_policy,
            "usePosWeight": args.use_pos_weight,
            "posWeightMax": args.pos_weight_max if args.use_pos_weight else None,
            "seed": args.seed,
            "epochsCompleted": epoch,
            "trainSamples": len(train_ds),
            "devSamples": len(dev_ds),
            "validSamples": len(valid_ds),
            "isFullDatasetRun": args.max_train_samples is None and args.max_val_samples is None,
            "trainLoss": train_loss,
            "trainAccuracy": train_accuracy,
            "devLoss": dev_metrics["loss"],
            "devAccuracy": dev_metrics["accuracy"],
            "devMacroAuroc": dev_metrics["macroAuroc"],
            "devMacroAuprc": dev_metrics["macroAuprc"],
            "devEvaluableClasses": dev_metrics["evaluableClasses"],
            "validLoss": valid_metrics["loss"],
            "validAccuracy": valid_metrics["accuracy"],
            "validChexpert5Auroc": valid_metrics["chexpert5Auroc"],
            "validMacroAuroc": valid_metrics["macroAuroc"],
            "validMacroAuprc": valid_metrics["macroAuprc"],
            "perClassDevMetrics": dev_metrics["perClass"],
            "perClassValidMetrics": valid_metrics["perClass"],
        }

        if selection_score >= best_score:
            best_score = selection_score
            best_summary = summary
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "backbone": args.backbone,
                "mode": mode,
                "labels": CHEXPERT_LABELS,
                "tabular_dim": TABULAR_INPUT_DIM,
                "training_summary": summary,
            }
            torch.save(checkpoint, output_checkpoint)

    summary_path.write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
    print(f"[{mode}] Saved checkpoint -> {output_checkpoint}")
    print(f"[{mode}] Saved summary    -> {summary_path}")
    return best_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, ablate, and evaluate CheXpert image-only vs multimodal models."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument(
        "--mode",
        choices=["multimodal", "image_only", "ablation"],
        default=DEFAULT_MODE,
    )
    parser.add_argument(
        "--backbone",
        choices=["resnet50", "resnet18"],
        default=DEFAULT_BACKBONE,
    )
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--uncertainty-policy", default=DEFAULT_UNCERTAINTY_POLICY)
    parser.add_argument(
        "--use-pos-weight",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_USE_POS_WEIGHT,
    )
    parser.add_argument("--pos-weight-max", type=float, default=DEFAULT_POS_WEIGHT_MAX)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--verbose", type=int, choices=[0, 1], default=DEFAULT_VERBOSE)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    train_ds, dev_ds, valid_ds = build_datasets(args)

    if args.mode == "multimodal":
        train_single_run(
            args=args,
            mode="multimodal",
            output_checkpoint=args.output,
            summary_path=args.output.parent / "training_summary.json",
            train_ds=train_ds,
            dev_ds=dev_ds,
            valid_ds=valid_ds,
        )
    elif args.mode == "image_only":
        img_ckpt = args.output.parent / "image_only_chexpert.pt"
        train_single_run(
            args=args,
            mode="image_only",
            output_checkpoint=img_ckpt,
            summary_path=args.output.parent / "image_only_summary.json",
            train_ds=train_ds,
            dev_ds=dev_ds,
            valid_ds=valid_ds,
        )
    else:
        img_ckpt = args.output.parent / "image_only_chexpert.pt"
        img_summary = train_single_run(
            args=args,
            mode="image_only",
            output_checkpoint=img_ckpt,
            summary_path=args.output.parent / "image_only_summary.json",
            train_ds=train_ds,
            dev_ds=dev_ds,
            valid_ds=valid_ds,
        )
        mm_summary = train_single_run(
            args=args,
            mode="multimodal",
            output_checkpoint=args.output,
            summary_path=args.output.parent / "training_summary.json",
            train_ds=train_ds,
            dev_ds=dev_ds,
            valid_ds=valid_ds,
        )

        img_cardio = img_summary["perClassDevMetrics"]["Cardiomegaly"]["auroc"]
        mm_cardio = mm_summary["perClassDevMetrics"]["Cardiomegaly"]["auroc"]
        img_valid_cardio = img_summary["perClassValidMetrics"]["Cardiomegaly"]["auroc"]
        mm_valid_cardio = mm_summary["perClassValidMetrics"]["Cardiomegaly"]["auroc"]

        ablation_report = {
            "backbone": args.backbone,
            "seed": args.seed,
            "epochs": args.epochs,
            "trainSamples": mm_summary["trainSamples"],
            "devSamples": mm_summary["devSamples"],
            "validSamples": mm_summary["validSamples"],
            "isFullDatasetRun": mm_summary["isFullDatasetRun"],
            "imageOnly": {
                "devMacroAuroc": img_summary["devMacroAuroc"],
                "devMacroAuprc": img_summary["devMacroAuprc"],
                "devCardiomegalyAuroc": img_cardio,
                "validChexpert5Auroc": img_summary["validChexpert5Auroc"],
                "validCardiomegalyAuroc": img_valid_cardio,
            },
            "multimodal": {
                "devMacroAuroc": mm_summary["devMacroAuroc"],
                "devMacroAuprc": mm_summary["devMacroAuprc"],
                "devCardiomegalyAuroc": mm_cardio,
                "validChexpert5Auroc": mm_summary["validChexpert5Auroc"],
                "validCardiomegalyAuroc": mm_valid_cardio,
            },
        }
        ablation_path = args.output.parent / "ablation_summary.json"
        ablation_path.write_text(json.dumps(ablation_report, indent=2), encoding="utf-8")
        print("Ablation summary:")
        print(json.dumps(ablation_report, indent=2))


if __name__ == "__main__":
    main()
