from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "forcasting_case_study.xlsx"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_REGISTRY_PATH = ARTIFACT_DIR / "model_registry.joblib"
FORECAST_OUTPUT_PATH = ARTIFACT_DIR / "next_8_weeks_forecast.csv"
METRICS_OUTPUT_PATH = ARTIFACT_DIR / "model_metrics.csv"

DATE_COL = "Date"
STATE_COL = "State"
TARGET_COL = "Total"
CATEGORY_COL = "Category"

FREQ = "W"          # Weekly forecast frequency
FORECAST_HORIZON = 8
VALIDATION_WEEKS = 8
RANDOM_STATE = 42
TF_ENABLE_ONEDNN_OPTS=0
