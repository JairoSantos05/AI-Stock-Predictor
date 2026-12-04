# S&P 500 Direction Predictor

This project uses a Random Forest model to predict whether the next S&P 500 trading session will close UP or DOWN / FLAT. The model uses S&P 500 price data and the CBOE SPX Put/Call Ratio.

## Run the app

Install Python 3.11 or newer, then run these commands from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Update data

Use the **Update Data** button in the app, or run:

```powershell
python scripts/update_data.py
```

The update downloads recent S&P 500 prices from Yahoo Finance, checks CBOE for the SPX Put/Call Ratio, rebuilds the model features, checks previous predictions, and creates a new prediction when all inputs are ready. CBOE may publish its daily data after market prices are available, so a prediction may be delayed until the ratio is available.

## Train the model

To train a new Random Forest model, run:

```powershell
python scripts/train_model.py
```

Daily updates do not retrain the model.

## Project files

- `app.py` – Streamlit app
- `market_data.py` – downloads data and prepares model features
- `model.py` – generates predictions and checks previous results
- `scripts/` – update and training scripts
- `models/` – saved Random Forest model and metadata
- `data/raw/` – collected market and Put/Call data
- `data/processed/` – model features, training data, and prediction history
- `notebooks/` – project experiments

The model uses 12 features, including returns, moving-average ratios, momentum, volatility, RSI, Put/Call Ratio, overnight gap, and intraday return. VIX and NASDAQ files from earlier experiments are kept in the project data but are not part of the current update process or model.

The model labels the next session UP when its UP score is at least 0.50; otherwise it predicts DOWN / FLAT. The scores are not calibrated probabilities. This is an academic project, not a trading tool.
