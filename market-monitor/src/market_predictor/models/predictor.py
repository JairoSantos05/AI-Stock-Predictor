from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

MODEL_FILE = ROOT / "artifacts" / "random_forest.joblib"
METADATA_FILE = ROOT / "artifacts" / "model_metadata.json"
FEATURE_FILE = ROOT / "data" / "processed" / "app_feature_history.csv"
MARKET_FILE = ROOT / "data" / "raw" / "app_market_prices.csv"
PREDICTION_FILE = ROOT / "data" / "processed" / "predictions.csv"


class PredictionNotReadyError(Exception):
    """Raised when the required completed-session data is unavailable."""


def generate_prediction():
    """Predict the next market session using the latest completed feature row."""

    for path in [MODEL_FILE, METADATA_FILE, FEATURE_FILE, MARKET_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required application file not found: {path}")

    model = joblib.load(MODEL_FILE)
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata["features"]
    threshold = float(metadata["prediction_threshold"])
    model_version = metadata["model_version"]

    if list(model.feature_names_in_) != features:
        raise ValueError("Model feature order does not match metadata.")

    data = pd.read_csv(FEATURE_FILE)
    missing = [c for c in features + ["Date"] if c not in data.columns]
    if missing:
        raise ValueError(f"Feature history is missing columns: {missing}")

    data["Date"] = pd.to_datetime(data["Date"], errors="raise").dt.normalize()
    data = data.sort_values("Date").dropna(subset=features).reset_index(drop=True)
    if data.empty:
        raise PredictionNotReadyError("No complete feature observations are available.")

    # Target is intentionally not used as an eligibility check. It is a label,
    # not a model input. The feature row remains the model's information cutoff.
    latest = data.iloc[-1]
    feature_date = latest["Date"]

    training_end = pd.Timestamp(metadata["training_end_date"]).normalize()
    if feature_date <= training_end:
        raise PredictionNotReadyError(
            f"Latest complete feature date ({feature_date.date()}) is not newer "
            f"than the model training cutoff ({training_end.date()})."
        )

    market = pd.read_csv(MARKET_FILE)
    if "Date" not in market.columns:
        raise ValueError("Market data is missing its Date column.")
    market["Date"] = pd.to_datetime(market["Date"], errors="coerce").dt.normalize()
    market = (
        market.dropna(subset=["Date"])
        .drop_duplicates(subset="Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # Target the first market session after the feature cutoff.
    future_sessions = market.loc[market["Date"] > feature_date, "Date"]
    if future_sessions.empty:
        raise PredictionNotReadyError(
            f"Feature data is current through {feature_date.date()}, but the "
            "market dataset does not yet contain the next session date. "
            "Update market data and try again."
        )
    target_date = future_sessions.iloc[0]

    X_latest = pd.DataFrame([latest[features].to_dict()], columns=features).astype(float)
    if not np.isfinite(X_latest.to_numpy()).all():
        raise ValueError("Latest feature observation contains invalid values.")

    scores = model.predict_proba(X_latest)[0]
    class_scores = dict(zip(model.classes_, scores))
    down_score = float(class_scores[0])
    up_score = float(class_scores[1])
    predicted_class = int(up_score >= threshold)
    direction = "UP" if predicted_class == 1 else "DOWN / FLAT"

    if PREDICTION_FILE.exists():
        history = pd.read_csv(PREDICTION_FILE)
    else:
        history = pd.DataFrame()

    # New records use prediction_date as the target session.
    if not history.empty and {"prediction_date", "model_version"}.issubset(history.columns):
        history_dates = pd.to_datetime(history["prediction_date"], errors="coerce").dt.normalize()
        duplicate = history[
            (history_dates == target_date)
            & (history["model_version"].astype(str) == str(model_version))
        ]
        if not duplicate.empty:
            print(f"Prediction already exists for target session {target_date.date()}.")
            return duplicate.iloc[0].to_dict()

    record = {
        "prediction_date": target_date.strftime("%Y-%m-%d"),
        "feature_date": feature_date.strftime("%Y-%m-%d"),
        "predicted_direction": direction,
        "predicted_class": predicted_class,
        "up_score": up_score,
        "down_score": down_score,
        "threshold": threshold,
        "model_version": model_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outcome_date": None,
        "actual_direction": None,
        "actual_return": None,
        "actual_class": None,
        "correct": None,
        "status": "PENDING",
    }

    new_record = pd.DataFrame([record])
    history = pd.concat([history, new_record], ignore_index=True) if not history.empty else new_record
    PREDICTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(PREDICTION_FILE, index=False)

    print("\nPREDICTION GENERATED")
    print("Prediction for:", target_date.date())
    print("Features through:", feature_date.date())
    print("Predicted direction:", direction)
    print("UP score:", f"{up_score:.4f}")
    print("DOWN / FLAT score:", f"{down_score:.4f}")
    print("Threshold:", threshold)
    print("Model version:", model_version)
    print("Status: PENDING")
    print("Saved to:", PREDICTION_FILE)
    return record
