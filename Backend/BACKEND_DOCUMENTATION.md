# Multimodal Medical AI Decision Support Backend — Technical Documentation

> **Safety Notice:** Research prototype only — not a medical device and not for clinical diagnosis, triage, or treatment. Model outputs are raw, uncalibrated research scores (`0.00–1.00`), and Grad-CAM overlays are qualitative visualizations rather than validated clinical explanations.

---

## 1. Directory Structure

```text
Backend/
├── app/
│   ├── __init__.py
│   └── main.py                     # FastAPI application, validation, /health & /analyze endpoints
├── artifacts/
│   ├── multimodal_chexpert.pt      # Saved PyTorch checkpoint (currently subset smoke-test weights)
│   └── training_summary.json       # Metrics and metadata from the latest training run
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, CheXpert labels, categories, constants
│   ├── dataset.py                  # CheXpert CSV loader, path resolution, image & tabular encoders
│   ├── model.py                    # MultimodalChestXrayNet (CNN + Tabular MLP + Fusion head)
│   └── gradcam.py                  # Qualitative Grad-CAM overlay generator
├── BACKEND_DOCUMENTATION.md        # Full backend documentation (this file)
├── README.md                       # Quickstart training & API commands
├── requirements.txt                # Python dependencies
└── train.py                        # Training & validation script with masked BCE and AUROC
```

---

## 2. Dependencies (`requirements.txt`)

| Package | Minimum Version | Purpose |
| --- | --- | --- |
| `fastapi` | `>=0.115.0` | HTTP API framework (`/health`, `/analyze`) |
| `uvicorn` | `>=0.30.0` | ASGI server |
| `torch` | `>=2.2.0` | Neural network training, inference, Grad-CAM |
| `torchvision` | `>=0.17.0` | `densenet121` / `resnet18` backbones & image transforms |
| `pillow` | `>=10.0.0` | Image decoding, validation, resizing, PNG encoding |
| `pandas` | `>=2.1.0` | Reading `train.csv` and `valid.csv` |
| `numpy` | `>=1.26.0` | Vectorized preprocessing & Grad-CAM heatmap blending |
| `scikit-learn` | `>=1.4.0` | Macro and per-class validation `roc_auc_score` |
| `python-multipart` | `>=0.0.9` | Optional `multipart/form-data` parsing on `/analyze` |

*(Note: `/analyze` supports `application/json` with base64 image encoding out of the box even if `python-multipart` is not installed.)*

---

## 3. Configuration & Constants (`src/config.py`)

- **Paths:**
  - `PROJECT_ROOT`: `Medical_modal_ai/`
  - `DATASET_DIR`: `Medical_modal_ai/Dataset/`
  - `ARTIFACTS_DIR`: `Backend/artifacts/`
  - `DEFAULT_CHECKPOINT_PATH`: `Backend/artifacts/multimodal_chexpert.pt`
- **Image Preprocessing:**
  - `IMAGE_SIZE = 224` (`224 × 224` RGB)
  - `IMAGENET_MEAN = (0.485, 0.456, 0.406)`
  - `IMAGENET_STD = (0.229, 0.224, 0.225)`
  - `MAX_IMAGE_BYTES = 10 * 1024 * 1024` (10 MB upload cap)
- **Tabular Categories:**
  - `SEX_CATEGORIES = ["Female", "Male", "Unknown"]`
  - `VIEW_CATEGORIES = ["Frontal", "Lateral", "Unknown"]`
  - `PROJECTION_CATEGORIES = ["AP", "PA", "Unknown"]`
  - `TABULAR_INPUT_DIM = 11`
- **Target Labels (`CHEXPERT_LABELS`, 14 classes):**
  1. `No Finding`
  2. `Enlarged Cardiomediastinum`
  3. `Cardiomegaly`
  4. `Lung Opacity`
  5. `Lung Lesion`
  6. `Edema`
  7. `Consolidation`
  8. `Pneumonia`
  9. `Atelectasis`
  10. `Pneumothorax`
  11. `Pleural Effusion`
  12. `Pleural Other`
  13. `Fracture`
  14. `Support Devices`

---

## 4. Dataset Pipeline (`src/dataset.py`)

### Path Mapping (`resolve_image_path`)
`Dataset/train.csv` (223,414 rows) and `Dataset/valid.csv` (234 rows) store paths prefixed with `CheXpert-v1.0-small/` (e.g., `CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg`). `resolve_image_path` strips the `CheXpert-v1.0-small/` prefix and resolves directly against `Dataset/`.

### Image Transforms (`build_image_transforms`)
- **Training (`is_train=True`):** `Resize((224, 224))` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(degrees=7)` → `ToTensor()` → `Normalize(IMAGENET_MEAN, IMAGENET_STD)`.
- **Validation / Inference (`is_train=False`):** `Resize((224, 224))` → `ToTensor()` → `Normalize(IMAGENET_MEAN, IMAGENET_STD)`.

### Tabular Feature Encoding (`encode_tabular_metadata`)
Encodes non-identifying study metadata into a fixed **11-element `float32` tensor**:
- **Index `0` (`age_scaled`):** `(age - 60.0) / 20.0` when `0.0 <= age <= 120.0`, else `0.0`.
- **Index `1` (`age_missing`):** `1.0` if age is missing/invalid, else `0.0`.
- **Indices `2–4` (`Sex` one-hot):** `[Female, Male, Unknown]`.
- **Indices `5–7` (`Frontal/Lateral` one-hot):** `[Frontal, Lateral, Unknown]`.
- **Indices `8–10` (`AP/PA` one-hot):** `[AP, PA, Unknown]`. When `view_position == "Lateral"`, projection is automatically forced to `"Unknown"` to match CheXpert's schema.

### CheXpert Uncertainty & Missing Label Handling (`CheXpertMultimodalDataset`)
Each row generates a `targets` tensor and a binary `mask` tensor (`[14]` each):
- Blank/`NaN` (unmentioned) values always get `mask = 0.0` so they do not contribute to the training loss.
- Uncertain (`-1.0`) labels follow `--uncertainty-policy`:
  - `ignore` *(default)*: `mask = 0.0` (excluded from loss).
  - `zeros`: `target = 0.0, mask = 1.0`.
  - `ones`: `target = 1.0, mask = 1.0`.
- Positive (`1.0`) and negative (`0.0`) labels get `mask = 1.0`.

---

## 5. Multimodal Model Architecture (`src/model.py`)

`MultimodalChestXrayNet` uses a **late-fusion** architecture combining two encoders:

```text
  Image [B, 3, 224, 224]                    Tabular Metadata [B, 11]
           │                                           │
           ▼                                           ▼
   Vision Backbone                              Tabular MLP Encoder
   (DenseNet-121 → 1024-d                       Linear(11→64) → LayerNorm
    or ResNet-18 → 512-d)                       → GELU → Dropout(0.15)
           │                                    → Linear(64→64) → GELU
           │                                           │
           └──────────────► Concat [B, D+64] ◄─────────┘
                                   │
                                   ▼
                             Fusion Head
                Linear(D+64 → 256) → LayerNorm → GELU
                     → Dropout(0.20) → Linear(256 → 14)
                                   │
                                   ▼
                       14 Raw Logits → Sigmoid (Inference)
```

- **Supported backbones:**
  - `densenet121` *(default)*: `vision_dim = 1024`; `gradcam_target_layer = vision_features.denseblock4`.
  - `resnet18`: `vision_dim = 512`; `gradcam_target_layer = vision_features[-1]` (`layer4`).
- `pretrained=False` by default so offline environments do not fail attempting weight downloads (`--pretrained` enables ImageNet initialization).

---

## 6. Qualitative Grad-CAM (`src/gradcam.py`)

`generate_gradcam_overlay(...)`:
1. Registers a forward hook and full backward hook on `model.gradcam_target_layer` (cleaned up in `finally` to prevent hook leaks).
2. Runs a forward pass with `image_tensor` + `tabular_tensor` and backpropagates the target logit (`logits[0, target_idx]`), where `target_idx` is the highest-scoring clinical finding excluding `"No Finding"`.
3. Computes channel-averaged gradient weights, applies `ReLU(sum(weights * activations))`, and min-max normalizes to `[0, 1]`.
4. Resizes the original image to at most `512px` on its longest side, converts it to grayscale RGB, blends a restrained colormap (`alpha = 0.48 * cam^1.15`), and returns `(data_url, target_label)` as `data:image/png;base64,...`.

---

## 7. Training & Evaluation Pipeline (`train.py`)

### Loss & Metrics
- **Loss (`masked_bce_loss`):** Computes `BCEWithLogitsLoss(reduction="none") * mask` normalized by `mask.sum().clamp_min(1.0)`.
- **Optimizer:** `AdamW(lr=3e-4, weight_decay=1e-4)`.
- **Evaluation (`evaluate`):** Computes masked `val_loss`, per-class `roc_auc_score` (on classes with both positive and negative valid labels), and `meanValAuroc`.
- **Checkpointing:** Saves best validation-loss weights to `--output` (`Backend/artifacts/multimodal_chexpert.pt`) containing `model_state_dict`, `backbone`, `labels`, `tabular_dim`, and `training_summary`, and writes `Backend/artifacts/training_summary.json`.

### CLI Arguments
| Flag | Default | Description |
| --- | --- | --- |
| `--dataset-dir` | `Dataset/` | Root folder containing `train.csv`, `valid.csv`, `train/`, `valid/` |
| `--output` | `Backend/artifacts/multimodal_chexpert.pt` | Checkpoint output path |
| `--backbone` | `densenet121` | `densenet121` or `resnet18` |
| `--pretrained` | `False` | Load torchvision ImageNet weights (requires cached or online weights) |
| `--uncertainty-policy` | `ignore` | `ignore`, `zeros`, or `ones` for `-1.0` labels |
| `--epochs` | `3` | Number of training epochs |
| `--batch-size` | `32` | Mini-batch size |
| `--lr` | `3e-4` | Learning rate |
| `--max-train-samples` | `None` | Optional subsample size (`None` uses full `train.csv`) |
| `--max-val-samples` | `None` | Optional validation subsample size |
| `--num-workers` | `0` | PyTorch `DataLoader` worker processes |

### Current Artifact Status (`artifacts/training_summary.json`)
A **CPU verification smoke test** was run to verify the pipeline end-to-end (`isFullDatasetRun: false`):
- **Command:** `python Backend/train.py --backbone densenet121 --epochs 1 --max-train-samples 64 --max-val-samples 32 --batch-size 16`
- **Measured Result:** `trainSamples=64`, `valSamples=32`, `epochsCompleted=1`, `trainLoss=0.5946`, `valLoss=0.8325`, `meanValAuroc=0.5719` (`densenet121`, `uncertaintyPolicy="ignore"`).
- **Full Training Command (GPU recommended):**
  ```powershell
  python Backend/train.py --backbone densenet121 --epochs 5 --batch-size 32 --num-workers 4
  ```

---

## 8. FastAPI Service (`app/main.py`)

### Startup & Configuration
- Loads checkpoint at startup via FastAPI `lifespan` (`runtime.load()`).
- Checkpoint path defaults to `Backend/artifacts/multimodal_chexpert.pt` and can be overridden with the `CHEXPERT_CHECKPOINT_PATH` environment variable.
- CORS allows local Vite origins (`http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:4173`, `http://127.0.0.1:4173`) for `GET`, `POST`, and `OPTIONS`.

### Endpoints

#### `GET /health`
Returns live server and model readiness without fabricating status:
```json
{
  "status": "ok",
  "connected": true,
  "modelLoaded": true,
  "modalities": ["image", "tabular_metadata"],
  "backbone": "densenet121",
  "checkpointPath": ".../Backend/artifacts/multimodal_chexpert.pt",
  "trainingSummary": { "...": "..." },
  "disclaimer": "Research prototype only — not for clinical diagnosis or treatment."
}
```
If no checkpoint file exists on disk, `status` is `"model_not_loaded"`, `connected` is `true`, and `modelLoaded` is `false`.

#### `POST /analyze`
Accepts either:
- **`application/json`**:
  ```json
  {
    "imageBase64": "<base64 or data URL>",
    "filename": "view1_frontal.jpg",
    "metadata": {
      "age": 73,
      "sex": "Male",
      "viewPosition": "Frontal",
      "projection": "AP"
    }
  }
  ```
- **`multipart/form-data`** (when `python-multipart` is installed): `image` file field + optional `age`, `sex`, `viewPosition`, `projection` form fields.

**Validation & Guardrails:**
- `503`: No trained model checkpoint loaded (`runtime.model is None`).
- `400`: Empty file, invalid/corrupt image bytes, invalid JSON, or presence of forbidden PII keys (`name`, `patientname`, `patientid`, `patient_id`, `dob`, `dateofbirth`, `date_of_birth`).
- `413`: Image exceeds `10 MB` (`MAX_IMAGE_BYTES`).
- `415`: Unsupported image format (anything other than `PNG` or `JPEG`) or unsupported `Content-Type`.
- `422`: Missing `imageBase64`/`image`, invalid base64, age outside `0–120`, or invalid `sex` / `viewPosition` / `projection` value.
- `501`: `multipart/form-data` sent when `python-multipart` is not installed.

**Response (`200 OK`):**
```json
{
  "modelId": "multimodal-densenet121-chexpert",
  "modalitiesUsed": ["image", "tabular_metadata"],
  "metadataApplied": {
    "age": 73.0,
    "sex": "Male",
    "viewPosition": "Frontal",
    "projection": "AP"
  },
  "scores": [
    { "label": "Support Devices", "score": 0.9052 }
  ],
  "explanation": {
    "imageUrl": "data:image/png;base64,...",
    "targetLabel": "Support Devices",
    "note": "Qualitative Grad-CAM visualization focused on 'Support Devices' (model score 0.91). Qualitative visualization only — not a validated clinical explanation."
  },
  "disclaimer": "Uncalibrated research model scores only — not for clinical diagnosis or treatment."
}
```
*(The `scores` list contains all 14 CheXpert labels sorted descending by raw sigmoid score.)*

---

## 9. Running & Verifying Locally

```powershell
# Start API server
uvicorn app.main:app --app-dir Backend --host 127.0.0.1 --port 8000
```

Verified checks performed on the current codebase:
- `python Backend/train.py --backbone densenet121 --epochs 1 --max-train-samples 64 --max-val-samples 32 --batch-size 16` → exited `0`, generated `multimodal_chexpert.pt` and `training_summary.json`.
- FastAPI `TestClient` suite → `GET /health` (`200 ok True`), `POST /analyze` (`200` with 14 scores + PNG Grad-CAM data URL), PII rejection (`400`), and invalid image rejection (`400`).
