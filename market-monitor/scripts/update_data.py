from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from market_data import (
    update_market_prices,
    update_put_call_ratio,
    prepare_historical_dataset
)
from model import update_prediction_outcomes, generate_prediction, PredictionNotReadyError



def main():
    print("Updating S&P 500 prices")
    update_market_prices()

    print("\nUpdating CBOE Put/Call Ratio")
    update_put_call_ratio()

    print("\nPreparing model data")
    prepare_historical_dataset()

    print("\nChecking previous predictions")
    update_prediction_outcomes()

    print("\nGenerating prediction")
    try:
        generate_prediction()
    except PredictionNotReadyError as error:
        print(f"Prediction not ready: {error}")

    print("\nUpdate finished")


if __name__ == "__main__":
    main()
