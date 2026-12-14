from __future__ import annotations

import base64
import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import CHEXPERT_LABELS
from src.model import MultimodalChestXrayNet

QUALITATIVE_EXPLANATION_LABEL = (
    "Qualitative visualization — not a validated clinical explanation."
)


def _apply_restrained_colormap(cam_norm: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] activation to a restrained teal -> ochre -> rosewood RGB overlay."""
    r = np.clip(255.0 * np.power(cam_norm, 0.85), 0, 255)
    g = np.clip(255.0 * (0.65 * np.sin(np.pi * cam_norm) + 0.15 * cam_norm), 0, 255)
    b = np.clip(255.0 * (0.75 * (1.0 - cam_norm) * np.sqrt(cam_norm + 1e-6)), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def select_gradcam_target_index(scores: list[float] | torch.Tensor) -> int:
    """Select the highest-scoring clinical finding index, excluding 'No Finding'."""
    score_list = scores.tolist() if isinstance(scores, torch.Tensor) else list(scores)
    clinical_indices = [
        idx for idx, label in enumerate(CHEXPERT_LABELS) if label != "No Finding"
    ]
    return max(clinical_indices, key=lambda idx: score_list[idx])


def generate_gradcam_overlay(
    model: MultimodalChestXrayNet,
    image_tensor: torch.Tensor,
    tabular_tensor: torch.Tensor | None,
    original_rgb: Image.Image,
    device: torch.device,
    target_idx: int | None = None,
    max_side: int = 512,
) -> dict[str, object]:
    """
    Compute qualitative Grad-CAM on the vision backbone's last convolutional block
    (denseblock4 / layer4) and return a PNG data URL with non-clinical labeling.
    """
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    fwd_handle = model.gradcam_target_layer.register_forward_hook(forward_hook)
    bwd_handle = model.gradcam_target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        img_in = image_tensor.unsqueeze(0).to(device).requires_grad_(True)
        tab_in = (
            tabular_tensor.unsqueeze(0).to(device)
            if model.mode == "multimodal" and tabular_tensor is not None
            else None
        )

        logits = model(img_in, tab_in)
        probs = torch.sigmoid(logits[0]).detach().cpu()

        chosen_idx = (
            target_idx if target_idx is not None else select_gradcam_target_index(probs)
        )
        target_logit = logits[0, chosen_idx]
        target_logit.backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        act = activations[0][0]   # [C, H, W]
        grad = gradients[0][0]  # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam)

        orig_w, orig_h = original_rgb.size
        scale = min(1.0, float(max_side) / float(max(orig_w, orig_h)))
        out_w = max(1, int(round(orig_w * scale)))
        out_h = max(1, int(round(orig_h * scale)))

        base_img = (
            original_rgb.convert("L")
            .convert("RGB")
            .resize((out_w, out_h), Image.Resampling.BILINEAR)
        )
        cam_uint8 = (cam_norm * 255.0).astype(np.uint8)
        cam_resized = (
            np.asarray(
                Image.fromarray(cam_uint8).resize((out_w, out_h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )

        heatmap_rgb = _apply_restrained_colormap(cam_resized).astype(np.float32)
        base_arr = np.asarray(base_img, dtype=np.float32)

        alpha = (0.48 * np.power(cam_resized, 1.15))[..., None]
        blended = np.clip((1.0 - alpha) * base_arr + alpha * heatmap_rgb, 0, 255).astype(
            np.uint8
        )

        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        target_label = CHEXPERT_LABELS[chosen_idx]
        target_score = round(float(probs[chosen_idx]), 4)

        return {
            "imageUrl": f"data:image/png;base64,{b64}",
            "targetLabel": target_label,
            "targetScore": target_score,
            "label": QUALITATIVE_EXPLANATION_LABEL,
            "note": (
                f"Focused on '{target_label}' (model score {target_score:.2f}). "
                f"{QUALITATIVE_EXPLANATION_LABEL}"
            ),
            "width": out_w,
            "height": out_h,
        }
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)
