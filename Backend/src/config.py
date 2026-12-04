from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
DEFAULT_CHECKPOINT_PATH = ARTIFACTS_DIR / "multimodal_chexpert.pt"

CHEXPERT_LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

SEX_CATEGORIES = ["Female", "Male", "Unknown"]
VIEW_CATEGORIES = ["Frontal", "Lateral", "Unknown"]
PROJECTION_CATEGORIES = ["AP", "PA", "Unknown"]

# 2 numeric age features (scaled_age, age_missing) + 3 + 3 + 3 one-hot features = 11
TABULAR_INPUT_DIM = 2 + len(SEX_CATEGORIES) + len(VIEW_CATEGORIES) + len(PROJECTION_CATEGORIES)

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
