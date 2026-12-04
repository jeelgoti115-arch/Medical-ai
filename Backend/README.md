# Multimodal Medical AI Research Backend

PyTorch + FastAPI multimodal pipeline pairing chest radiograph images (`train/`, `valid/`) with non-identifying tabular clinical metadata (`Age`, `Sex`, `Frontal/Lateral`, `AP/PA`) from `Dataset/train.csv` and `Dataset/valid.csv`.

> **Research prototype only — not for clinical diagnosis or treatment.**

## Training

Smoke test on a small CPU subset:

```powershell
python Backend/train.py --backbone densenet121 --epochs 1 --max-train-samples 128 --max-val-samples 64 --batch-size 16
```

Full CheXpert training (GPU recommended):

```powershell
python Backend/train.py --backbone densenet121 --epochs 5 --batch-size 32 --num-workers 4
```

## Running the API

```powershell
uvicorn app.main:app --app-dir Backend --host 127.0.0.1 --port 8000
```
