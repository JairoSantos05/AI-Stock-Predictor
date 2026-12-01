from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo
import math

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PREDICTION_FILE = ROOT / "data" / "processed" / "predictions.csv"
MARKET_FILE = ROOT / "data" / "raw" / "app_market_prices.csv"
EASTERN = ZoneInfo("America/New_York")
MARKET_CLOSE_BUFFER = time(16, 15)  # buffer after the regular 4:00 PM ET close


def _session_is_closed(target_date):
    """Only evaluate today's session after the regular close buffer."""
    now = datetime.now(EASTERN)
    target_date = pd.Timestamp(target_date).date()
    if target_date < now.date():
        return True
    if target_date > now.date():
        return False
    return now.time() >= MARKET_CLOSE_BUFFER


def update_prediction_outcomes():
    """Evaluate predictions only after the target market session has closed."""

    if not PREDICTION_FILE.exists():
        print("No prediction history exists yet.")
        print("Outcome tracker is ready for future predictions.")
        return

    if not MARKET_FILE.exists():
        raise FileNotFoundError(f"Market data not found: {MARKET_FILE}")

    predictions = pd.read_csv(PREDICTION_FILE)
    if predictions.empty:
        print("Prediction history is empty.")
        return

    required = {"prediction_date", "predicted_class", "status"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Predictions file missing required columns: {sorted(missing)}")

    for column in ["feature_date", "outcome_date", "actual_direction", "actual_return", "actual_class", "correct"]:
        if column not in predictions.columns:
            predictions[column] = pd.Series(index=predictions.index, dtype="object")
        else:
            predictions[column] = predictions[column].astype("object")

    market = pd.read_csv(MARKET_FILE)
    if not {"Date", "SP500_Close"}.issubset(market.columns):
        raise ValueError("Market data must include Date and SP500_Close.")

    market["Date"] = pd.to_datetime(market["Date"], errors="coerce").dt.normalize()
    market["SP500_Close"] = pd.to_numeric(market["SP500_Close"], errors="coerce")
    market = (
        market.dropna(subset=["Date"])
        .drop_duplicates(subset="Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    market_dates = market["Date"].tolist()
    market_lookup = market.set_index("Date")
    date_positions = {date: i for i, date in enumerate(market_dates)}

    predictions["prediction_date"] = pd.to_datetime(
        predictions["prediction_date"], errors="coerce"
    ).dt.normalize()

    updated_count = 0
    for index, prediction in predictions.iterrows():
        if str(prediction["status"]).upper() != "PENDING":
            continue

        prediction_date = prediction["prediction_date"]
        if pd.isna(prediction_date):
            continue

        # New-format rows: prediction_date is target date, feature_date is cutoff.
        # Legacy rows: prediction_date was the feature cutoff; target is next session.
        has_feature_date = pd.notna(prediction.get("feature_date"))
        if has_feature_date:
            target_date = prediction_date
            if target_date not in date_positions:
                continue
            target_position = date_positions[target_date]
            if target_position == 0:
                continue
            previous_date = market_dates[target_position - 1]
        else:
            if prediction_date not in date_positions:
                continue
            position = date_positions[prediction_date]
            if position + 1 >= len(market_dates):
                continue
            previous_date = prediction_date
            target_date = market_dates[position + 1]

        # Don't treat a partial intraday quote as a final closing outcome.
        if not _session_is_closed(target_date):
            continue

        previous_close = float(market_lookup.loc[previous_date, "SP500_Close"])
        target_close = float(market_lookup.loc[target_date, "SP500_Close"])
        if (
            not math.isfinite(previous_close)
            or not math.isfinite(target_close)
            or previous_close <= 0
            or target_close <= 0
        ):
            print(f"Skipping {target_date.date()}: invalid closing price data.")
            continue

        actual_return = target_close / previous_close - 1
        actual_class = int(actual_return > 0)
        actual_direction = "UP" if actual_class == 1 else "DOWN / FLAT"
        predicted_class = int(prediction["predicted_class"])

        predictions.at[index, "outcome_date"] = target_date.strftime("%Y-%m-%d")
        predictions.at[index, "actual_direction"] = actual_direction
        predictions.at[index, "actual_return"] = actual_return
        predictions.at[index, "actual_class"] = actual_class
        predictions.at[index, "correct"] = predicted_class == actual_class
        predictions.at[index, "status"] = "EVALUATED"
        updated_count += 1

    predictions["prediction_date"] = predictions["prediction_date"].dt.strftime("%Y-%m-%d")
    predictions["outcome_date"] = pd.to_datetime(
        predictions["outcome_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    predictions["feature_date"] = pd.to_datetime(
        predictions["feature_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    predictions.to_csv(PREDICTION_FILE, index=False)

    evaluated = predictions[predictions["status"].astype(str).str.upper() == "EVALUATED"]
    pending = predictions[predictions["status"].astype(str).str.upper() == "PENDING"]
    print("\nPREDICTION OUTCOME UPDATE")
    print("Newly evaluated predictions:", updated_count)
    print("Total evaluated predictions:", len(evaluated))
    print("Still pending:", len(pending))

    if not evaluated.empty:
        correct_values = (
            evaluated["correct"].astype(str).str.strip().str.lower()
            .map({"true": True, "false": False, "1": True, "0": False})
        )
        valid_correct = correct_values.dropna()
        if not valid_correct.empty:
            print("Historical prediction accuracy:", f"{valid_correct.mean():.2%}")
        else:
            print("Accuracy unavailable: no valid outcomes.")

        print("\nMost recent evaluated predictions:")
        cols = [c for c in ["prediction_date", "feature_date", "predicted_direction", "actual_direction", "actual_return", "correct"] if c in evaluated.columns]
        print(evaluated.tail(5)[cols].to_string(index=False))

    print("\nSaved:", PREDICTION_FILE)
    return predictions
