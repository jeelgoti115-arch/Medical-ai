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
Medical-ai/
├── Backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py                     # FastAPI server (/health, /analyze, CORS, PII & image guards)
│   ├── artifacts/
│   │   ├── splits/                     # Patient-grouped CSVs, NPZ masks, prepare_summary.json
│   │   ├── multimodal_chexpert.pt      # Best multimodal checkpoint
│   │   ├── training_summary.json       # Multimodal training & validation metrics
│   │   ├── image_only_chexpert.pt      # Baseline image-only checkpoint from ablation
│   │   ├── image_only_summary.json     # Baseline image-only metrics
│   │   └── ablation_summary.json       # Side-by-side image-only vs. multimodal comparison
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py                   # Paths, 14 CheXpert labels, age bounds (1–120), constants
│   │   ├── prepare_data.py             # Cleaning, dropping null/0 Age rows, splits, loss_mask
│   │   ├── dataset.py                  # CheXpertMultimodalDataset, transforms, 11-dim encoder
│   │   ├── model.py                    # MultimodalChestXrayNet (ResNet-50 / ResNet-18 / DenseNet-121 + MLP)
│   │   └── gradcam.py                  # Hook-based qualitative Grad-CAM PNG overlay generator
│   ├── tests/
│   │   ├── test_api.py                 # End-to-end API unittest suite
│   │   └── test_train_metrics.py       # Masked accuracy metric unit tests
│   ├── train.py                        # Training, ablation, live progress bar, AUROC/AUPRC evaluation
│   ├── train.ipynb                     # Exploratory data analysis & Age/label cleaning (train.csv)
│   └── valid.ipynb                     # Exploratory data analysis & visualization (valid.csv)
├── Dataset/
│   ├── train/                          # Training chest X-ray JPEGs (8-bit grayscale 'L')
│   ├── valid/                          # Benchmark validation JPEGs
│   ├── train.csv                       # 223,414 raw rows (223,411 after dropping invalid Age == 0 rows)
│   └── valid.csv                       # 234 rows across 200 patients (0 patient overlap)
├── Frontend/
│   ├── src/
│   │   ├── Components/                 # Header, ImageUploadCard, ResultsPanel, ExplainabilityPanel,
│   │   │                               # MethodologyFooter, Icons, App
│   │   ├── services/analysisService.js # /health & JSON base64 /analyze API client
│   │   ├── utils/imageValidation.js    # PNG/JPG MIME, size (<= 10 MB), and decode validation
│   │   ├── index.css                   # Tailwind CSS v4 styles
│   │   └── main.jsx                    # React entry point
│   ├── .env.example                    # VITE_API_BASE_URL=http://127.0.0.1:8000
│   ├── .env.local                      # Local frontend API endpoint override
│   └── package.json                    # React 19, Vite 7, Tailwind CSS v4
├── jeelenv/                            # Python 3.11.9 virtual environment
├── requirements.txt                    # Python dependencies (shared backend & notebook environment)
├── PROJECT_PLAN.md                     # 8-step implementation plan
└── README.md                           # Project & usage documentation
```

---

## 2. How the System Works End-to-End

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Frontend (React + Vite + Tailwind CSS v4)                               │
│  • Modality 1: PNG / JPG radiograph (<= 10 MB, validated & previewed)   │
│  • Modality 2: Optional non-identifying metadata (Age, Sex, View, AP/PA)│
│  • GET /health  -> verifies connected + modelLoaded before enabling run │
│  • POST /analyze -> sends JSON { imageBase64, filename, metadata }      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP (CORS: localhost:5173 / 127.0.0.1:5173)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Backend API (FastAPI in Backend/app/main.py)                            │
│  1. Rejects PII keys (name, patientId, dob, etc.) -> 400                │
│  2. Validates PNG/JPG image (<= 10 MB) -> 400 / 413 / 415               │
│  3. Validates Age (1–120), Sex, View, Projection (Lateral -> Unknown)   │
│  4. Preprocesses image [1, 3, 224, 224] + tabular vector [1, 11]        │
│  5. Runs MultimodalChestXrayNet -> Sigmoid -> 14 sorted scores          │
│  6. Runs Grad-CAM on last conv block for top clinical finding -> PNG    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Dataset & Cleaning (`Dataset/` + `Backend/src/prepare_data.py`)
- **`train.csv`:** `223,414` raw rows across `64,540` patients (`0` overlap with `valid.csv`). `3` rows with invalid `Age == 0` are converted to `NaN` and dropped, leaving **`223,411` valid rows** (matching `Backend/train.ipynb`).
- **`valid.csv`:** `234` rows across `200` unique patients with manually verified binary labels.
- **CheXpert Label Semantics (`build_target_and_mask_arrays`):**
  - Blank / `NaN` entries (not mentioned in radiology reports) are mapped to **`0.0`** (`loss_mask = 1.0`), matching `valid.csv` and `Backend/train.ipynb`.
  - Uncertain `-1.0` entries follow `--uncertainty-policy` (default **`U-Zeros`**, with `U-Ones` and `U-Ignore` also supported).
- **14 Target Findings (`CHEXPERT_LABELS` in `Backend/src/config.py`):**
  `No Finding`, `Enlarged Cardiomediastinum`, `Cardiomegaly`, `Lung Opacity`, `Lung Lesion`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`, `Pleural Effusion`, `Pleural Other`, `Fracture`, `Support Devices`.
- **Patient-Grouped Split:** `prepare_data.py` splits cleaned `train.csv` `90% / 10%` by `patient_id` (`GroupShuffleSplit`, `seed=42`) into `train_split.csv` and `dev_split.csv` with `0` patient overlap, while keeping `valid_clean.csv` as the CheXpert-5 benchmark (`Cardiomegaly`, `Edema`, `Consolidation`, `Atelectasis`, `Pleural Effusion`).

### Multimodal Model Architecture (`Backend/src/model.py`)
`MultimodalChestXrayNet` fuses two branches (`mode="multimodal"`, plus `mode="image_only"` for ablation):
1. **Modality 1 — Vision Encoder (ImageNet pretrained by default):**
   - `resnet50` *(default)*: `2048`-dim pooled feature vector.
   - `densenet121`: `1024`-dim pooled feature vector (classic CheXpert architecture).
   - `resnet18`: `512`-dim pooled feature vector (lightweight baseline).
2. **Modality 2 — Tabular MLP Encoder:**
   - Takes an **11-dim `float32` vector**: `[age_scaled, age_missing, sex_one_hot(3), view_one_hot(3), projection_one_hot(3)]`.
   - `Linear(11 → 64) → LayerNorm → GELU → Dropout(0.15) → Linear(64 → 64) → GELU`.
3. **Fusion & Output Head:**
   - Concatenates `[vision_emb, tab_emb]` → `Linear(in → 512) → LayerNorm → GELU → Dropout(0.30) → Linear(512 → 14)` raw logits.
   - `Sigmoid` is applied at evaluation and inference to yield `0.00–1.00` model scores.

### Training Defaults (`Backend/train.py`)
- `DEFAULT_MODE = "multimodal"`
- `DEFAULT_BACKBONE = "resnet50"` (also supports `densenet121` and `resnet18`)
- `DEFAULT_PRETRAINED = True` (ImageNet pretrained weights)
- `DEFAULT_EPOCHS = 5`
- `DEFAULT_BATCH_SIZE = 32`
- `DEFAULT_LR = 1e-4` (with `3×` head LR multiplier, 5% linear warmup, and cosine decay)
- `DEFAULT_WEIGHT_DECAY = 1e-4`
- `DEFAULT_LABEL_SMOOTHING = 0.02`
- `DEFAULT_GRAD_CLIP_NORM = 1.0`
- `DEFAULT_UNCERTAINTY_POLICY = "U-Zeros"`
- `DEFAULT_USE_POS_WEIGHT = False` (calibrated unweighted BCE; `--use-pos-weight` optional)
- **Chest X-Ray Augmentations (`Backend/src/dataset.py`):** `RandomResizedCrop(224, scale=(0.85, 1.0))`, `RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05))`, and `ColorJitter(brightness=0.15, contrast=0.15)` (horizontal flip omitted to preserve anatomical laterality).

### Qualitative Grad-CAM (`Backend/src/gradcam.py`)
- Registers forward and full backward hooks on `gradcam_target_layer` (`vision_features[-1]`) and removes both handles in a `finally` block.
- Automatically selects the highest-scoring clinical finding excluding `No Finding`, computes ReLU-weighted channel activations, resizes (`<= 512px`), and returns a `data:image/png;base64,...` overlay labeled *"Qualitative visualization — not a validated clinical explanation."*

---

## 3. Step-by-Step Commands (Run One by One)

Run every command from the project root (`Medical-ai/`) unless noted otherwise.

### Step 1 — Environment Setup (Run Once)

1. **Install Python dependencies:**
   ```powershell
   jeelenv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Linux / activated venv: `pip install -r requirements.txt`)*

2. **Install Frontend dependencies:**
   ```powershell
   npm --prefix Frontend install
   ```

---

### Step 2 — Data Preparation & Model Training (Run One by One)

1. **Clean the dataset, drop invalid `Age == 0` / null rows, and generate patient-grouped splits & `U-Zeros` masks:**
   ```powershell
   jeelenv\Scripts\python.exe Backend\src\prepare_data.py --uncertainty-policy U-Zeros
   ```
   *(Generates `Backend/artifacts/splits/{train_split.csv, dev_split.csv, valid_clean.csv, *_targets_mask.npz, prepare_summary.json}`.)*

2. **Train the Multimodal Model (uses built-in defaults: `resnet50`, `pretrained=True`, `epochs=5`, `lr=1e-4`, `U-Zeros`, `label_smoothing=0.02`):**
   ```powershell
   jeelenv\Scripts\python.exe Backend\train.py
   ```
   *(Saves `Backend/artifacts/multimodal_chexpert.pt` and `Backend/artifacts/training_summary.json`.)*

   **Optional training variations (use instead of or after command 2):**
   - **Train with DenseNet-121 (recommended alternative CheXpert backbone):**
     ```powershell
     jeelenv\Scripts\python.exe Backend\train.py --backbone densenet121 --epochs 5 --batch-size 32
     ```
   - **Run image-only vs. multimodal ablation study:**
     ```powershell
     jeelenv\Scripts\python.exe Backend\train.py --mode ablation --backbone resnet50 --epochs 5
     ```
   - **Fast CPU smoke run (small subset, 1 epoch):**
     ```powershell
     jeelenv\Scripts\python.exe Backend\train.py --backbone resnet18 --epochs 1 --max-train-samples 256 --max-val-samples 64 --batch-size 16
     ```

   *(Available CLI flags: `--mode [multimodal|image_only|ablation]`, `--backbone [resnet50|resnet18|densenet121]`, `--pretrained` / `--no-pretrained`, `--uncertainty-policy [U-Zeros|U-Ones|U-Ignore]`, `--use-pos-weight` / `--no-use-pos-weight`, `--pos-weight-max`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--label-smoothing`, `--grad-clip-norm`, `--seed`, `--max-train-samples`, `--max-val-samples`, `--num-workers`, `--verbose [0|1]`, `--dataset-dir`, `--splits-dir`, `--output`.)*

---

### Step 3 — Live Running (Run One by One)

1. **Ensure Frontend API environment file exists (`Frontend/.env.local`):**
   ```powershell
   Copy-Item Frontend\.env.example Frontend\.env.local -Force
   ```
   *(Sets `VITE_API_BASE_URL=http://127.0.0.1:8000`.)*

2. **Terminal 1 — Start the FastAPI Backend (`http://127.0.0.1:8000`):**
   ```powershell
   jeelenv\Scripts\python.exe -m uvicorn app.main:app --app-dir Backend --host 127.0.0.1 --port 8000
   ```
   *(Optionally set `$env:CHEXPERT_CHECKPOINT_PATH="Backend/artifacts/multimodal_chexpert.pt"` before starting Uvicorn to point to a specific checkpoint.)*

3. **Terminal 2 — Start the React Frontend (`http://localhost:5173`):**
   ```powershell
   npm --prefix Frontend run dev
   ```

4. **Verify live connection & open the app:**
   - Check backend health: open `http://127.0.0.1:8000/health` (should show `"connected": true`, `"modelLoaded": true`, `"status": "ok"`).
   - Open `http://localhost:5173` in your browser, upload a PNG/JPG chest radiograph, enter optional metadata (`Age` `1–120`, `Sex`, `View`, `Projection`), and run analysis.

---

### Step 4 — Optional Automated Verification Commands

Run these individually if you want to verify tests and frontend builds:

1. **Backend unit & API tests:**
   ```powershell
   jeelenv\Scripts\python.exe -m unittest discover -s Backend/tests -v
   ```

2. **Frontend lint check:**
   ```powershell
   npm --prefix Frontend run lint
   ```

3. **Frontend production build:**
   ```powershell
   npm --prefix Frontend run build
   ```
