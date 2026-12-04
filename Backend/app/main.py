from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import torch

from src.config import (
    CHEXPERT_LABELS,
    DEFAULT_CHECKPOINT_PATH,
    MAX_IMAGE_BYTES,
    PROJECTION_CATEGORIES,
    SEX_CATEGORIES,
    TABULAR_INPUT_DIM,
    VIEW_CATEGORIES,
)
from src.dataset import build_image_transforms, encode_tabular_metadata
from src.gradcam import generate_gradcam_overlay
from src.model import MultimodalChestXrayNet

FORBIDDEN_PII_KEYS = {"name", "patientname", "patientid", "patient_id", "dob", "dateofbirth", "date_of_birth"}


class ModelRuntime:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: MultimodalChestXrayNet | None = None
        self.backbone: str | None = None
        self.checkpoint_path: Path = Path(
            os.environ.get("CHEXPERT_CHECKPOINT_PATH", str(DEFAULT_CHECKPOINT_PATH))
        )
        self.training_summary: dict[str, Any] | None = None
        self.transform = build_image_transforms(is_train=False)

    def load(self) -> None:
        if not self.checkpoint_path.exists():
            self.model = None
            self.backbone = None
            self.training_summary = None
            return

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        backbone = checkpoint.get("backbone", "densenet121")
        tabular_dim = int(checkpoint.get("tabular_dim", TABULAR_INPUT_DIM))
        model = MultimodalChestXrayNet(
            backbone=backbone,
            num_classes=len(CHEXPERT_LABELS),
            tabular_dim=tabular_dim,
            pretrained=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        self.model = model
        self.backbone = backbone
        self.training_summary = checkpoint.get("training_summary")


runtime = ModelRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(
    title="Multimodal Medical AI Decision Support Backend (Research Prototype)",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _validate_and_normalize_metadata(raw_meta: dict[str, Any]) -> dict[str, Any]:
    lowered_keys = {str(k).lower() for k in raw_meta.keys()}
    if lowered_keys & FORBIDDEN_PII_KEYS:
        raise HTTPException(
            status_code=400,
            detail="Identifying patient fields (name, ID, date of birth) are not permitted.",
        )

    age_raw = raw_meta.get("age")
    age: float | None = None
    if age_raw not in (None, "", "null"):
        try:
            age = float(age_raw)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Age must be a number between 0 and 120.") from exc
        if not (0.0 <= age <= 120.0):
            raise HTTPException(status_code=422, detail="Age must be between 0 and 120 years.")

    sex = str(raw_meta.get("sex") or "Unknown").strip() or "Unknown"
    if sex not in SEX_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Sex must be one of: {', '.join(SEX_CATEGORIES)}.",
        )

    view_pos = str(raw_meta.get("viewPosition") or raw_meta.get("view_position") or "Unknown").strip() or "Unknown"
    if view_pos not in VIEW_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"viewPosition must be one of: {', '.join(VIEW_CATEGORIES)}.",
        )

    projection = str(raw_meta.get("projection") or "Unknown").strip() or "Unknown"
    if view_pos == "Lateral":
        projection = "Unknown"
    elif projection not in PROJECTION_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"projection must be one of: {', '.join(PROJECTION_CATEGORIES)}.",
        )

    return {
        "age": age,
        "sex": sex,
        "viewPosition": view_pos,
        "projection": projection,
    }


def _decode_and_validate_image(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
        img = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PNG or JPG image.") from exc

    if img.format not in {"PNG", "JPEG"}:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Only PNG and JPG/JPEG images are accepted.",
        )

    return img.convert("RGB")


async def _parse_request_payload(request: Request) -> tuple[bytes, dict[str, Any]]:
    content_type = (request.headers.get("content-type") or "").lower()

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request payload.") from exc

        b64_raw = body.get("imageBase64")
        if not isinstance(b64_raw, str) or not b64_raw.strip():
            raise HTTPException(status_code=422, detail="imageBase64 is required.")

        if "," in b64_raw and b64_raw.lstrip().startswith("data:"):
            b64_raw = b64_raw.split(",", 1)[1]

        try:
            image_bytes = base64.b64decode(b64_raw, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Invalid base64 image encoding.") from exc

        metadata = _validate_and_normalize_metadata(body.get("metadata") or {})
        return image_bytes, metadata

    if "multipart/form-data" in content_type:
        try:
            form = await request.form()
        except RuntimeError as exc:
            raise HTTPException(
                status_code=501,
                detail="Multipart upload requires python-multipart, or send application/json.",
            ) from exc

        upload = form.get("image")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=422, detail="Missing 'image' file in form data.")

        image_bytes = await upload.read()
        metadata = _validate_and_normalize_metadata(
            {
                "age": form.get("age"),
                "sex": form.get("sex"),
                "viewPosition": form.get("viewPosition"),
                "projection": form.get("projection"),
            }
        )
        return image_bytes, metadata

    raise HTTPException(
        status_code=415,
        detail="Send either application/json or multipart/form-data.",
    )


@app.get("/health")
def health() -> dict[str, Any]:
    model_loaded = runtime.model is not None
    return {
        "status": "ok" if model_loaded else "model_not_loaded",
        "connected": True,
        "modelLoaded": model_loaded,
        "modalities": ["image", "tabular_metadata"],
        "backbone": runtime.backbone,
        "checkpointPath": str(runtime.checkpoint_path),
        "trainingSummary": runtime.training_summary,
        "disclaimer": "Research prototype only — not for clinical diagnosis or treatment.",
    }


@app.post("/analyze")
async def analyze(request: Request) -> dict[str, Any]:
    if runtime.model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model checkpoint is loaded. Run Backend/train.py first.",
        )

    image_bytes, metadata = await _parse_request_payload(request)
    original_rgb = _decode_and_validate_image(image_bytes)

    image_tensor = runtime.transform(original_rgb)
    tabular_tensor = encode_tabular_metadata(
        age=metadata["age"],
        sex=metadata["sex"],
        view_position=metadata["viewPosition"],
        projection=metadata["projection"],
    )

    with torch.no_grad():
        logits = runtime.model(
            image_tensor.unsqueeze(0).to(runtime.device),
            tabular_tensor.unsqueeze(0).to(runtime.device),
        )
        probs = torch.sigmoid(logits[0]).cpu().tolist()

    scored_items = [
        {"label": label, "score": round(float(score), 4)}
        for label, score in zip(CHEXPERT_LABELS, probs)
    ]

    # Pick top finding (excluding 'No Finding' when pathology scores exist) for qualitative Grad-CAM
    pathology_indices = [i for i, lbl in enumerate(CHEXPERT_LABELS) if lbl != "No Finding"]
    target_idx = max(pathology_indices, key=lambda i: probs[i])

    gradcam_url, target_label = generate_gradcam_overlay(
        model=runtime.model,
        image_tensor=image_tensor,
        tabular_tensor=tabular_tensor,
        original_rgb=original_rgb,
        target_idx=target_idx,
        device=runtime.device,
    )

    scored_items.sort(key=lambda item: item["score"], reverse=True)

    return {
        "modelId": f"multimodal-{runtime.backbone}-chexpert",
        "modalitiesUsed": ["image", "tabular_metadata"],
        "metadataApplied": metadata,
        "scores": scored_items,
        "explanation": {
            "imageUrl": gradcam_url,
            "targetLabel": target_label,
            "note": (
                f"Qualitative Grad-CAM visualization focused on '{target_label}' "
                f"(model score {probs[target_idx]:.2f}). Qualitative visualization only — "
                "not a validated clinical explanation."
            ),
        },
        "disclaimer": "Uncalibrated research model scores only — not for clinical diagnosis or treatment.",
    }
