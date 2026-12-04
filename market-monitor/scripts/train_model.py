from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "app_training_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "random_forest.joblib"
METADATA_FILE = MODEL_DIR / "model_metadata.json"

FEATURES = [
    "Daily_Return",
    "MA5_Ratio",
    "MA10_Ratio",
    "MA20_Ratio",
    "Momentum5",
    "Momentum10",
    "Volatility10",
    "Volatility20",
    "RSI",
    "Put_Call_Ratio",
    "Overnight_Gap",
    "Intraday_Return",
]


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)
    required = FEATURES + ["Date", "Target"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")

    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    X = data[FEATURES].copy()
    y = data["Target"].astype(int)

    if X.empty or X.isna().any().any():
        raise ValueError("Training data is empty or has missing feature values.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training data contains invalid feature values.")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both classes, 0 and 1.")

    print("Training rows:", len(data))
    print("Date range:", data["Date"].min().date(), "to", data["Date"].max().date())
    print(y.value_counts().rename(index={0: "DOWN / FLAT", 1: "UP"}))

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    metadata = {
        "model_name": "Random Forest",
        "model_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_observations": int(len(data)),
        "training_start_date": data["Date"].min().strftime("%Y-%m-%d"),
        "training_end_date": data["Date"].max().strftime("%Y-%m-%d"),
        "features": FEATURES,
        "target_definition": "1 = next S&P 500 session return > 0; 0 = return <= 0",
        "prediction_threshold": 0.5,
        "target_counts": {
            "DOWN_FLAT": int((y == 0).sum()),
            "UP": int((y == 1).sum()),
        },
        "model_parameters": model.get_params(),
        "sklearn_version": sklearn.__version__,
    }
    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    saved_model = joblib.load(MODEL_FILE)
    if list(saved_model.feature_names_in_) != FEATURES:
        raise RuntimeError("Saved model has an unexpected feature order.")

    print("Model saved:", MODEL_FILE)
    print("Metadata saved:", METADATA_FILE)


if __name__ == "__main__":
    main()
