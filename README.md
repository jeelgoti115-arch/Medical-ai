# Multimodal Medical AI Decision Support System

An academic research prototype pairing **chest radiograph images** with **non-identifying clinical metadata** (`Age`, `Sex`, `Frontal/Lateral` view, `AP/PA` projection) using a PyTorch late-fusion network, qualitative Grad-CAM overlays, a FastAPI inference server, and a React + Tailwind CSS v4 frontend.

> **Research Prototype Only — Not for Clinical Diagnosis or Treatment**
> - Not a medical device; never provides diagnoses, disease probabilities, risk tiers, or treatment advice.
> - Model predictions are raw, uncalibrated **model scores (`0.00–1.00`)**.
> - Grad-CAM overlays are **qualitative visualizations — not validated clinical explanations**.
> - No patient names, IDs, or dates of birth are collected or accepted.

---

## 1. Repository Layout

```text
Medical_modal_ai/
├── Backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py                    # FastAPI server (/health, /analyze, CORS, validation guards)
│   ├── artifacts/
│   │   ├── splits/                    # Patient-grouped CSVs, NPZ masks, prepare_summary.json
│   │   ├── multimodal_chexpert.pt     # Best multimodal checkpoint (currently CPU subset run)
│   │   ├── training_summary.json      # Multimodal training & validation metrics
│   │   ├── image_only_chexpert.pt     # Baseline image-only checkpoint from ablation
│   │   ├── image_only_summary.json    # Baseline image-only metrics
│   │   └── ablation_summary.json      # Side-by-side image-only vs. multimodal comparison
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py                  # Paths, 14 CheXpert labels, tabular categories, constants
│   │   ├── prepare_data.py            # Cleaning, patient-grouped split, loss_mask generation
│   │   ├── dataset.py                 # CheXpertMultimodalDataset, image transforms, 11-dim encoder
│   │   ├── model.py                   # MultimodalChestXrayNet (DenseNet-121 / ResNet-18 + MLP)
│   │   └── gradcam.py                 # Hook-based qualitative Grad-CAM PNG overlay generator
│   ├── tests/
│   │   └── test_api.py                # End-to-end API unittest suite (6 tests)
│   ├── train.py                       # Training, ablation, and AUROC/AUPRC evaluation script
│   ├── train.ipynb                    # Exploratory data analysis & visualization (train.csv)
│   ├── valid.ipynb                    # Exploratory data analysis & visualization (valid.csv)
│   └── requirements.txt               # Python dependencies
├── Dataset/
│   ├── train/                         # Training chest X-ray JPEGs (8-bit grayscale 'L')
│   ├── valid/                         # Benchmark validation JPEGs
│   ├── train.csv                      # 223,414 rows across 64,540 patients
│   └── valid.csv                      # 234 rows across 200 patients (0 patient overlap)
├── Frontend/
│   ├── src/
│   │   ├── Components/                # Header, ImageUploadCard, ResultsPanel, ExplainabilityPanel, MethodologyFooter, App
│   │   ├── services/analysisService.js# Health check & JSON base64 /analyze client
│   │   └── utils/imageValidation.js   # PNG/JPG MIME, size (<=10 MB), and decode validation
│   ├── .env.example / .env.local      # VITE_API_BASE_URL=http://127.0.0.1:8000
│   └── package.json                   # React 19, Vite 7, Tailwind CSS v4
├── jeelenv/                           # Python 3.11.9 virtual environment
└── PROJECT_PLAN.md                    # 8-step implementation plan
```

---

## 2. How the System Works End-to-End

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Frontend (React + Vite + Tailwind v4)                                   │
│  • Modality 1: PNG / JPG radiograph (<= 10 MB, validated & previewed)   │
│  • Modality 2: Optional non-identifying metadata (Age, Sex, View, AP/PA)│
│  • GET /health  -> verifies connected + modelLoaded before enabling UI   │
│  • POST /analyze -> sends JSON { imageBase64, filename, metadata }      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP (CORS: localhost:5173 / 127.0.0.1:5173)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Backend API (FastAPI in Backend/app/main.py)                            │
│  1. Rejects PII keys (name, patientId, dob) -> 400                      │
│  2. Validates PNG/JPG (<= 10 MB) -> 400 / 413 / 415                     │
│  3. Validates Age (0–120), Sex, View, Projection (Lateral -> Unknown)   │
│  4. Preprocesses image [1, 3, 224, 224] + tabular vector [1, 11]        │
│  5. Runs MultimodalChestXrayNet -> Sigmoid -> 14 sorted scores          │
│  6. Runs Grad-CAM on last conv block for top clinical finding -> PNG    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Dataset (`Dataset/` — CheXpert-v1.0-small)
- **`train.csv`:** `223,414` rows across `64,540` unique patients (`0` overlap with `valid.csv`).
- **`valid.csv`:** `234` rows across `200` unique patients with clean binary labels (`0` `NaN`, `0` `-1.0`).
- **14 Target Findings (`CHEXPERT_LABELS`):**
  `No Finding`, `Enlarged Cardiomediastinum`, `Cardiomegaly`, `Lung Opacity`, `Lung Lesion`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`, `Pleural Effusion`, `Pleural Other`, `Fracture`, `Support Devices`.
- **Why an internal dev split is needed:** In `valid.csv`, `Fracture` has `0` positives and `Lung Lesion` / `Pleural Other` have `1` positive each. `prepare_data.py` therefore splits `train.csv` `90% / 10%` by `patient_id` so all 14 labels can be evaluated without patient leakage, while keeping `valid.csv` as the CheXpert-5 benchmark (`Cardiomegaly`, `Edema`, `Consolidation`, `Atelectasis`, `Pleural Effusion`).

### Multimodal Model Architecture (`Backend/src/model.py`)
`MultimodalChestXrayNet` fuses two branches (`mode="multimodal"`, plus `mode="image_only"` for ablation):
1. **Modality 1 — Vision Encoder:**
   - `densenet121` *(default)*: `1024`-dim pooled feature vector; `gradcam_target_layer = vision_features.denseblock4`.
   - `resnet18`: `512`-dim pooled feature vector; `gradcam_target_layer = vision_features[-1]` (`layer4`).
2. **Modality 2 — Tabular MLP Encoder:**
   - Takes an **11-dim `float32` vector**: `[age_scaled, age_missing, sex_one_hot(3), view_one_hot(3), projection_one_hot(3)]`.
   - `Linear(11 → 64) → LayerNorm → GELU → Dropout(0.15) → Linear(64 → 64) → GELU`.
3. **Fusion & Output Head:**
   - Concatenates `[vision_emb, tab_emb]` (`1088`-dim for DenseNet-121, `576`-dim for ResNet-18) → `Linear(in → 256) → LayerNorm → GELU → Dropout(0.20) → Linear(256 → 14)` raw logits.
   - `Sigmoid` is applied at evaluation and inference to yield `0.00–1.00` model scores.

### Qualitative Grad-CAM (`Backend/src/gradcam.py`)
- Registers forward and full backward hooks on `gradcam_target_layer` and removes both handles in a `finally` block.
- Automatically selects the highest-scoring clinical finding excluding `No Finding` (`select_gradcam_target_index`).
- Computes ReLU-weighted channel activations, resizes (`<= 512px` longest side), blends over the grayscale radiograph, and returns a `data:image/png;base64,...` overlay labeled *"Qualitative visualization — not a validated clinical explanation."*

---

## 3. Environment Setup

Python `3.11.9` virtual environment (`jeelenv/`) is already configured with `Backend/requirements.txt`:

```powershell
# Activate virtual environment (if running interactively)
.\jeelenv\Scripts\Activate.ps1

# Install or update backend packages
jeelenv\Scripts\python.exe -m pip install -r Backend\requirements.txt

# Install frontend packages (if needed)
npm --prefix Frontend install
```

---

## 4. How Data Preparation & Training Work

### Step A — Prepare Cleaned Splits & `loss_mask` (`Backend/src/prepare_data.py`)
```powershell
jeelenv\Scripts\python.exe Backend\src\prepare_data.py --uncertainty-policy U-Ignore
```
What this script does:
1. **Path normalization:** Strips `CheXpert-v1.0-small/` so every row resolves directly to `Dataset/train/...` or `Dataset/valid/...`.
2. **Metadata standardization:**
   - `Sex` → `['Female', 'Male', 'Unknown']`
   - `Age` → keeps `[0, 120]`, computes `age_scaled = (Age - 60.0) / 20.0` + `age_missing` flag
   - `Frontal/Lateral` → `['Frontal', 'Lateral', 'Unknown']`
   - `AP/PA` → maps `NaN`, rare `LL`/`RL`, and `Lateral` rows to `'Not Applicable'`
3. **Patient-grouped split:** Extracts `patient_id` (`patient\d+`) and runs `GroupShuffleSplit` (`90% / 10%`, `seed=42`), asserting `0` patient overlap:
   - `train_split.csv`: `201,035` rows (`58,086` patients)
   - `dev_split.csv`: `22,379` rows (`6,454` patients)
   - `valid_clean.csv`: `234` rows (`200` patients)
4. **`loss_mask` generation:** Saves `train_targets_mask.npz`, `dev_targets_mask.npz`, `valid_targets_mask.npz` (`targets` and `loss_mask` matrices `[N, 14]`):
   - `NaN` always gets `loss_mask = 0.0`.
   - Known `1.0`/`0.0` get `loss_mask = 1.0`.
   - Uncertain `-1.0` follows `--uncertainty-policy`: `U-Ignore` (`loss_mask = 0`), `U-Zeros` (`target = 0, mask = 1`), or `U-Ones` (`target = 1, mask = 1`).

### Step B — Train & Evaluate (`Backend/train.py`)
`train.py` optimizes **masked `BCEWithLogitsLoss`** (with optional clamped `pos_weight` via `--use-pos-weight` to handle rare positive labels like `Pneumonia`, `Lung Lesion`, `Pleural Other`, `Fracture`) using `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, and automatic mixed precision (`torch.amp`) when CUDA is available. Best checkpoints are selected by `dev_split` macro AUROC and saved with `training_summary.json`.

#### 1. CPU Smoke Test (Subset Verification)
```powershell
jeelenv\Scripts\python.exe Backend\train.py --mode multimodal --backbone densenet121 --epochs 1 --max-train-samples 128 --max-val-samples 64 --batch-size 16 --use-pos-weight
```

#### 2. Image-Only vs. Multimodal Ablation
```powershell
jeelenv\Scripts\python.exe Backend\train.py --mode ablation --backbone resnet18 --epochs 1 --max-train-samples 128 --max-val-samples 64 --batch-size 16 --use-pos-weight
```
Compares `image_only` vs. `multimodal` under identical splits/seeds and writes `Backend/artifacts/ablation_summary.json`.

#### 3. Full Dataset Training (CUDA GPU Recommended for 201,035 Train Rows)
```powershell
# Train multimodal DenseNet-121 across the full 90% train split and evaluate on 10% dev + valid.csv
jeelenv\Scripts\python.exe Backend\train.py --mode multimodal --backbone densenet121 --epochs 5 --batch-size 32 --num-workers 4 --use-pos-weight

# Or run full image-only vs. multimodal ablation
jeelenv\Scripts\python.exe Backend\train.py --mode ablation --backbone densenet121 --epochs 5 --batch-size 32 --num-workers 4 --use-pos-weight
```
*(Add `--pretrained` if you want torchvision ImageNet weights when internet access or cached weights are available.)*

#### Current Smoke-Test Artifact Status (`isFullDatasetRun: false`)
The checkpoint currently saved in `Backend/artifacts/multimodal_chexpert.pt` is from the CPU subset verification run (`128` train / `64` dev / `234` valid, `1` epoch, `densenet121`, `U-Ignore`, `--use-pos-weight`):
- `trainLoss`: `0.6168` | `devLoss`: `0.5113` | `devMacroAuroc`: `0.6979` | `devMacroAuprc`: `0.7931` | `validChexpert5Auroc`: `0.5797`
- When a subset checkpoint is loaded, the Frontend automatically displays a **Subset research checkpoint** notice.

---

## 5. Running & Testing Locally

### Run Backend & Frontend
```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
jeelenv\Scripts\python.exe -m uvicorn app.main:app --app-dir Backend --host 127.0.0.1 --port 8000

# Terminal 2 — Vite React Frontend (http://localhost:5173)
npm --prefix Frontend run dev
```

### Automated Verification Commands
```powershell
# Backend API tests (6 tests: /health, /analyze JSON & multipart, Lateral AP/PA guard, PII/image guards, 503 missing-checkpoint guard)
jeelenv\Scripts\python.exe -m unittest discover -s Backend/tests -v

# Frontend ESLint & production bundle
npm --prefix Frontend run lint
npm --prefix Frontend run build
```
