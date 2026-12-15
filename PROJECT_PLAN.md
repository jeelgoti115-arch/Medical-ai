# Multimodal Medical AI Decision Support System — Step-by-Step Project Plan

> **Research & Safety Notice:** This system is an academic research and education prototype only — not a medical device and not for clinical diagnosis, triage, or treatment. All model predictions are uncalibrated **model scores (`0.00–1.00`)**, and Grad-CAM heatmaps are **qualitative visualizations**, not validated clinical explanations. No patient names, IDs, or dates of birth are collected.

---

## Current Snapshot (Verified Workspace State)

- **Frontend (`Frontend/`):** React 19 + Vite + Tailwind CSS v4 UI is complete and builds cleanly (`npm run lint` and `npm run build` pass). Already collects Modality 1 (PNG/JPG radiograph) and Modality 2 (non-identifying metadata: `Age`, `Sex`, `View position`, `Projection`) and points `VITE_API_BASE_URL` to `http://127.0.0.1:8000` in `.env.local`.
- **Backend (`Backend/`):** Currently holds two exploratory/preprocessing notebooks:
  - `Backend/train.ipynb` — reads `Dataset/train.csv` (`223,414 × 19`), fills `label_cols` `NaN → 0` and `-1 → 0` (`U-Zeros`), fills `AP/PA` `NaN → 'Not Applicable'`, plots all-feature heatmap, `Sex` vs `Age`, and `Frontal/Lateral` vs `AP/PA` subplots.
  - `Backend/valid.ipynb` — reads `Dataset/valid.csv` (`234 × 19`), fills `AP/PA` `NaN → 'Not Applicable'`, plots all-feature heatmap and `Frontal/Lateral` vs `AP/PA` subplots.
- **Dataset (`Dataset/`):** CheXpert-v1.0-small (`64,540` train patients / `223,414` rows; `200` valid patients / `234` rows; `0` patient overlap). Images are 8-bit grayscale (`L` mode) JPEGs (~`320×320` to `390×320` px).
- **Python Environments:**
  - `jeelenv/` exists in the root directory (currently minimal; `pandas` is not yet installed there).
  - System `Python 3.11.9` has `torch 2.15.0+cpu` (`cuda: False`), `torchvision`, `pandas`, `numpy`, `pillow`, `scikit-learn`, `fastapi`, `uvicorn` (`python-multipart` is not installed).

---

## Step-by-Step Execution Plan

### Step 1 — Virtual Environment & Project Dependencies
1. Activate `jeelenv` (`.\jeelenv\Scripts\Activate.ps1`).
2. Create `Backend/requirements.txt` containing:
   - `fastapi`, `uvicorn`, `python-multipart`
   - `torch`, `torchvision`
   - `pillow`, `pandas`, `numpy`, `scikit-learn`
   - `matplotlib`, `seaborn`, `ipykernel`
3. Install dependencies into `jeelenv` (`pip install -r Backend/requirements.txt`) and verify `torch`, `cuda` availability, and `fastapi` imports.

---

### Step 2 — Data Cleaning & Patient-Grouped Splitting (`Backend/src/prepare_data.py`)
Build a reproducible data-preparation script extending what was explored in `train.ipynb` and `valid.ipynb`:
1. **Path normalization:** Strip the `CheXpert-v1.0-small/` prefix from `Path` so every row resolves directly to `Dataset/train/...` or `Dataset/valid/...`.
2. **Metadata standardization:**
   - `Sex`: map to `['Female', 'Male', 'Unknown']` (handles the 1 `'Unknown'` row in `train.csv`).
   - `Age`: keep `0–120` (note: `3` rows in `train.csv` have `Age == 0`); scale as `(age - 60.0) / 20.0` with an `age_missing` binary flag.
   - `Frontal/Lateral`: `['Frontal', 'Lateral', 'Unknown']`.
   - `AP/PA`: fill `NaN` and rare `LL`/`RL` (`17` rows in `train.csv`) as `'Not Applicable'` / `'Unknown'`.
3. **Patient-grouped split (anti-leakage):**
   - Extract `patient_id` from `Path` (`patient\d+`).
   - Split `train.csv` by unique `patient_id` (`90%` train / `10%` internal dev) using `GroupShuffleSplit` and save manifests under `Backend/artifacts/splits/`.
   - *Why:* `valid.csv` has `0` `Fracture` positives and only `1` `Lung Lesion` / `Pleural Other` positive, so an internal patient-grouped dev split is required to evaluate all 14 labels while keeping `valid.csv` as the clean benchmark set.
4. **Uncertainty & missing label masking:**
   - Generate a `loss_mask` (`0` for `NaN`, `1` for known labels) instead of silently converting all `NaN` values to `0`, and make `-1.0` handling configurable (`U-Zeros`, `U-Ones`, or `U-Ignore`).

---

### Step 3 — PyTorch Multimodal Dataset & Transforms (`Backend/src/dataset.py`)
1. **Image pipeline:** Convert grayscale `L` JPEGs to `RGB`, resize to `224×224`, apply light training augmentations (`RandomHorizontalFlip`, `RandomRotation(7°)`), and normalize with ImageNet mean/std.
2. **Tabular pipeline:** Encode `[age_scaled, age_missing, sex_one_hot(3), view_one_hot(3), projection_one_hot(3)]` into an **11-dimensional `float32` vector**.
3. **Dataset output:** Return `(image_tensor, tabular_tensor, targets_tensor[14], mask_tensor[14])`.

---

### Step 4 — Multimodal Model Architecture (`Backend/src/model.py`)
1. **Modality 1 (Vision Encoder):** `DenseNet-121` (1024-dim pooled feature vector; retain `denseblock4` for Grad-CAM) or `ResNet-18` (512-dim for fast CPU prototyping).
2. **Modality 2 (Tabular MLP Encoder):** `Linear(11 → 64) → LayerNorm → GELU → Dropout(0.15) → Linear(64 → 64) → GELU`.
3. **Fusion & Prediction Head:** Concatenate `[vision_features, tabular_features]` (`1088-dim`) → `Linear(1088 → 256) → LayerNorm → GELU → Dropout(0.2) → Linear(256 → 14)` raw logits (`Sigmoid` applied at inference).

---done

### Step 5 — Training, Ablation & Evaluation (`Backend/train.py`)
1. **Smoke test first (CPU):** Run 1 epoch on a small patient subset (`--max-train-samples 128 --max-val-samples 64`) to verify loss convergence, memory, and checkpoint saving.
2. **Image-only vs. Multimodal ablation:** Train an image-only baseline and the multimodal (`image + metadata`) model with identical splits/seeds to measure whether metadata improves `Cardiomegaly` (`AP` vs `PA` projection) and macro AUROC.
3. **Full training (GPU recommended for 223,414 rows):**
   - Masked `BCEWithLogitsLoss` with optional clamped `pos_weight` for rare labels (`Pneumonia`, `Lung Lesion`, `Pleural Other`, `Fracture`).
   - `AdamW` + cosine learning-rate scheduler.
4. **Validation & artifact export:**
   - Compute per-class and macro **AUROC** + **AUPRC** on the 10% internal patient-dev split (all 14 classes) and CheXpert-5 AUROC (`Cardiomegaly`, `Edema`, `Consolidation`, `Atelectasis`, `Pleural Effusion`) on `Dataset/valid.csv`.
   - Save best checkpoint (`Backend/artifacts/multimodal_chexpert.pt`) and metrics summary (`Backend/artifacts/training_summary.json` with `isFullDatasetRun`, sample counts, and AUROC scores).

---

### Step 6 — Qualitative Grad-CAM Explainability (`Backend/src/gradcam.py`)
1. Register forward and backward hooks on the vision backbone's last convolutional block (`denseblock4` / `layer4`), always removing hooks in a `finally` block.
2. Backpropagate the highest-scoring clinical finding (excluding `No Finding`).
3. Resize the normalized CAM overlay (`<= 512px`), blend smoothly over the grayscale radiograph, and return a PNG `data:image/png;base64,...` URL labeled as a **qualitative visualization — not a validated clinical explanation**.

---

### Step 7 — FastAPI Inference Server (`Backend/app/main.py`)
1. **`GET /health`:** Load checkpoint in FastAPI `lifespan` and return real readiness (`connected`, `modelLoaded`, `backbone`, `trainingSummary`, `modalities: ["image", "tabular_metadata"]`).
2. **`POST /analyze`:**
   - Accept `application/json` (`{ imageBase64, filename, metadata }`) and `multipart/form-data`.
   - Validate PNG/JPG image (`<= 10 MB`), validate `age` (`0–120` or null), `sex`, `viewPosition`, `projection` (forcing `projection = Unknown` on `Lateral`), and reject any PII fields (`name`, `patientId`, `dob`).
   - Return `14` sorted model scores (`0.00–1.00`), the qualitative Grad-CAM overlay, and safety disclaimer.
3. **CORS:** Allow local Vite origins (`http://localhost:5173`, `http://127.0.0.1:5173`).

---done

### Step 8 — End-to-End Verification & Launch
1. **Backend tests:** Run `pytest` / FastAPI `TestClient` checks covering `/health`, `/analyze` on `Dataset/valid/` samples, lateral `AP/PA` handling, PII rejection (`400`), oversized/corrupt image rejection (`400`/`413`/`415`), and missing-checkpoint handling (`503`).
2. **Frontend checks:** Run `npm --prefix Frontend run lint` and `npm --prefix Frontend run build`.
3. **Live run:**
   - Start Backend: `uvicorn app.main:app --app-dir Backend --host 127.0.0.1 --port 8000`
   - Start Frontend: `npm --prefix Frontend run dev`
   - Test in browser with sample radiographs from `Dataset/valid/` across all UI states (valid upload, invalid file, analyzing, real scores + Grad-CAM, backend stopped/retry).
