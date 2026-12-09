"""Central configuration for PlantCare AI.

All shared hyperparameters, directory paths, preprocessing constants, and
prediction reliability thresholds are defined here so training, evaluation,
unit testing, and the Streamlit web application remain strictly consistent.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Directory Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw" / "color"
SPLITS_DIR: Path = DATA_DIR / "splits"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
EVALUATION_DIR: Path = RESULTS_DIR / "evaluation"
PLOTS_DIR: Path = RESULTS_DIR / "plots"
DIAGRAMS_DIR: Path = PROJECT_ROOT / "diagrams"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Default artifact filenames
CNN_MODEL_PATH: Path = MODELS_DIR / "custom_cnn_best.keras"
EFFICIENTNET_MODEL_PATH: Path = MODELS_DIR / "efficientnetb0_best.keras"
CLASS_NAMES_PATH: Path = MODELS_DIR / "class_names.json"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# ---------------------------------------------------------------------------
# Reproducibility & Dataset Splitting
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# ---------------------------------------------------------------------------
# Image Preprocessing & Validation Constants
# ---------------------------------------------------------------------------
IMG_HEIGHT: int = 224
IMG_WIDTH: int = 224
IMG_SIZE: tuple[int, int] = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS: int = 3
INPUT_SHAPE: tuple[int, int, int] = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
MIN_IMAGE_WIDTH: int = 64
MIN_IMAGE_HEIGHT: int = 64
MAX_IMAGE_FILE_MB: float = 15.0

# ---------------------------------------------------------------------------
# Training Hyperparameters (Default GPU / Full Mode vs. CPU-Friendly Mode)
# ---------------------------------------------------------------------------
DEFAULT_BATCH_SIZE: int = 32
CNN_EPOCHS: int = 25
EFFICIENTNET_HEAD_EPOCHS: int = 12
EFFICIENTNET_FINETUNE_EPOCHS: int = 10
EFFICIENTNET_UNFREEZE_LAYERS: int = 30

CNN_LEARNING_RATE: float = 1e-3
EFFICIENTNET_HEAD_LR: float = 1e-3
EFFICIENTNET_FINETUNE_LR: float = 1e-5
EARLY_STOPPING_PATIENCE: int = 5
REDUCE_LR_PATIENCE: int = 3

# Reduced configuration for CPU-only Windows laptops without a dedicated GPU
CPU_FAST_CONFIG: dict = {
    "max_images_per_class": 150,
    "batch_size": 16,
    "cnn_epochs": 10,
    "efficientnet_head_epochs": 6,
    "efficientnet_finetune_epochs": 4,
    "unfreeze_layers": 20,
}

# ---------------------------------------------------------------------------
# Prediction Reliability & Out-of-Distribution (OOD) Heuristic Thresholds
# ---------------------------------------------------------------------------
# Note: These thresholds provide heuristic uncertainty warnings and are
# estimates rather than mathematical guarantees of correctness.
LOW_CONFIDENCE_THRESHOLD: float = 0.65
MARGIN_AMBIGUITY_THRESHOLD: float = 0.15
NORMALIZED_ENTROPY_OOD_THRESHOLD: float = 0.45
MIN_LEAF_COLOR_RATIO: float = 0.05
