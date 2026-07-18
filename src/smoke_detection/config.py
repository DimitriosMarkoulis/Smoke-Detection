from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "smoke_detection.arff"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "smoke_detection_with_time.csv"
MODELS_DIR = PROJECT_ROOT / "models"
TARGET_COLUMN = "Fire_Alarm"
