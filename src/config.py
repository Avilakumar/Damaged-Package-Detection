from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(os.environ["PACKAGE_DATASET_DIR"]).expanduser().resolve() if os.getenv("PACKAGE_DATASET_DIR") else PROJECT_ROOT.parent / "Damaged-Package-Detection" / "damaged-and-intact-packages"
DAMAGED_DIR = DATASET_ROOT / "damaged"
INTACT_DIR = DATASET_ROOT / "intact"

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_MANIFEST = DATA_DIR / "split_manifest.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
CLASS_NAMES = ["damaged", "intact"]
NUM_CLASSES = len(CLASS_NAMES)
EPOCHS_CNN, EPOCHS_MOBILENET = 25, 20
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

def validate_dataset():
    missing = [str(p) for p in (DAMAGED_DIR, INTACT_DIR) if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Dataset folders missing:\n" + "\n".join(missing) +
            "\nSet PACKAGE_DATASET_DIR to the folder containing damaged/ and intact/."
        )
