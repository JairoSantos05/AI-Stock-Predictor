from datetime import datetime, timezone
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "random_forest.joblib"
METADATA_FILE = ROOT / "models" / "model_metadata.json"
FEATURE_FILE = ROOT / "data" / "processed" / "app_feature_history.csv"
PREDICTION_FILE = ROOT / "data" / "processed" / "predictions.csv"
PRICE_FILE = ROOT / "data" / "raw" / "sp500_recent.csv"


class PredictionNotReadyError(Exception):
    pass


def generate_prediction():
    for path in (MODEL_FILE, METADATA_FILE, FEATURE_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    model = joblib.load(MODEL_FILE)
    with open(METADATA_FILE, encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata["features"]
    if list(model.feature_names_in_) != features:
        raise ValueError("Model features do not match the model metadata.")

    data = pd.read_csv(FEATURE_FILE)
    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    data["Target"] = pd.to_numeric(data["Target"], errors="coerce")
    data = data.sort_values("Date").dropna(subset=features)
    if data.empty:
        raise PredictionNotReadyError("No complete feature rows are available.")

    latest = data.iloc[-1]
    if pd.notna(latest["Target"]):
        raise PredictionNotReadyError("The latest market session already has a known result.")
    if latest["Date"] <= pd.Timestamp(metadata["training_end_date"]):
        raise PredictionNotReadyError("The latest feature date is not newer than the training data.")

    values = pd.DataFrame([latest[features].to_dict()], columns=features).astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("The latest feature row contains invalid values.")

    scores = dict(zip(model.classes_, model.predict_proba(values)[0]))
    up_score = float(scores[1])
    down_score = float(scores[0])
    predicted_class = int(up_score >= float(metadata["prediction_threshold"]))

    prediction_date = latest["Date"].strftime("%Y-%m-%d")
    model_version = metadata["model_version"]

    if PREDICTION_FILE.exists():
        history = pd.read_csv(PREDICTION_FILE)
        duplicate = history[
            (history["prediction_date"].astype(str) == prediction_date)
            & (history["model_version"].astype(str) == str(model_version))
        ]
        if not duplicate.empty:
            print(f"Prediction already exists for {prediction_date}.")
            return duplicate.iloc[0].to_dict()
    else:
        history = pd.DataFrame()

    record = {
        "prediction_date": prediction_date,
        "predicted_direction": "UP" if predicted_class else "DOWN / FLAT",
        "predicted_class": predicted_class,
        "up_score": up_score,
        "down_score": down_score,
        "threshold": float(metadata["prediction_threshold"]),
        "model_version": model_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outcome_date": None,
        "actual_direction": None,
        "actual_return": None,
        "actual_class": None,
        "correct": None,
        "status": "PENDING",
    }

    history = pd.concat([history, pd.DataFrame([record])], ignore_index=True)
    PREDICTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(PREDICTION_FILE, index=False)

    print(f"Prediction for {prediction_date}: {record['predicted_direction']}")
    print(f"UP score: {up_score:.2%}")
    print(f"DOWN / FLAT score: {down_score:.2%}")
    return record


def update_prediction_outcomes():
    if not PREDICTION_FILE.exists():
        print("No prediction history found.")
        return
    if not PRICE_FILE.exists():
        raise FileNotFoundError(f"Market data not found: {PRICE_FILE}")

    predictions = pd.read_csv(PREDICTION_FILE)
    if predictions.empty:
        print("Prediction history is empty.")
        return

    market = pd.read_csv(PRICE_FILE)
    market["Date"] = pd.to_datetime(market["Date"]).dt.normalize()
    market = market.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    market["Next_Date"] = market["Date"].shift(-1)
    market = market.set_index("Date")
    predictions["prediction_date"] = pd.to_datetime(predictions["prediction_date"]).dt.normalize()

    for column in ["outcome_date", "actual_direction", "actual_return", "actual_class", "correct"]:
        if column not in predictions.columns:
            predictions[column] = pd.Series(index=predictions.index, dtype="object")
        else:
            predictions[column] = predictions[column].astype("object")

    updated = 0
    for index, prediction in predictions.iterrows():
        if prediction["status"] != "PENDING" or prediction["prediction_date"] not in market.index:
            continue

        row = market.loc[prediction["prediction_date"]]
        next_date = row["Next_Date"]
        if pd.isna(next_date):
            continue

        current_close = float(row["SP500_Close"])
        next_close = float(market.loc[next_date, "SP500_Close"])
        if not math.isfinite(current_close) or not math.isfinite(next_close):
            continue
        if current_close <= 0 or next_close <= 0:
            continue

        actual_return = next_close / current_close - 1
        actual_class = int(actual_return > 0)
        predictions.at[index, "outcome_date"] = next_date.strftime("%Y-%m-%d")
        predictions.at[index, "actual_direction"] = "UP" if actual_class else "DOWN / FLAT"
        predictions.at[index, "actual_return"] = actual_return
        predictions.at[index, "actual_class"] = actual_class
        predictions.at[index, "correct"] = int(prediction["predicted_class"]) == actual_class
        predictions.at[index, "status"] = "EVALUATED"
        updated += 1

    predictions["prediction_date"] = predictions["prediction_date"].dt.strftime("%Y-%m-%d")
    predictions.to_csv(PREDICTION_FILE, index=False)

    print(f"New results: {updated}")
    evaluated = predictions[predictions["status"] == "EVALUATED"]
    if not evaluated.empty:
        correct = evaluated["correct"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
        print(f"Historical accuracy: {correct.mean():.2%}")
    return predictions
