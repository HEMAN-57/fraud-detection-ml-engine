"""Configuration and hyperparameters for fraud detection pipeline."""

from pathlib import Path
from typing import Any, Dict, List

# ── Random state for reproducibility ──────────────────────────────────────────
RANDOM_STATE = 42

# ── Directory structure ───────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"

# Ensure output directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ── File paths ────────────────────────────────────────────────────────────────
DATA_PATH = DATA_DIR / "creditcard.csv"
MODEL_PATH = MODELS_DIR / "xgb_fraud_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# ── Column sets ───────────────────────────────────────────────────────────────
# V1..V28 are PCA-transformed components; Time and Amount are raw.
NUMERIC_COLUMNS: List[str] = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
LABEL_COLUMNS: List[str] = ["Class"]

# ── Optuna hyperparameter search bounds ──────────────────────────────────────
OPTUNA_PARAMS: Dict[str, Any] = {
    "n_trials": 15,
    "objective": "max",
    "metric": "pr_auc",  # Maximizing PR-AUC across 5-Fold CV
    "sampler_seed": RANDOM_STATE,
}

# ── XGBoost parameter search space ───────────────────────────────────────────
XGB_SEARCH_SPACE: Dict[str, Any] = {
    "max_depth": {"type": "int", "low": 3, "high": 10},
    "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
    "n_estimators": {"type": "int", "low": 50, "high": 500},
    "subsample": {"type": "float", "low": 0.5, "high": 1.0},
    "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0},
    "scale_pos_weight": {"type": "int", "low": 1, "high": 100},
}

# ── CV configuration ─────────────────────────────────────────────────────────
CV_FOLDS = 5
TEST_SIZE = 0.20