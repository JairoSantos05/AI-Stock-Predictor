S&P 500 DIRECTION PREDICTOR
===========================

PROJECT OVERVIEW
----------------
This project uses a Random Forest machine learning model to predict whether
the next S&P 500 trading session will close UP or DOWN / FLAT. It uses S&P 500
price data and the CBOE SPX Put/Call Ratio.

REQUIREMENTS
------------
- Windows 10 or 11
- Python 3.11 or newer
- Internet connection for data updates
- Visual Studio Code (recommended)

INSTALLATION
------------
1. Extract the project ZIP file.
2. Open the StockMarket folder in Visual Studio Code.
3. Open Terminal > New Terminal.
4. Create and activate a virtual environment:

      python -m venv .venv
      .\.venv\Scripts\Activate.ps1

5. Install the required packages:

      python -m pip install -r requirements.txt

RUN THE APPLICATION
-------------------
Run this command from the project folder:

      python -m streamlit run app.py

The app opens in your browser. If it does not, visit:

      http://localhost:8501

To stop the app, press Ctrl+C in the terminal.

UPDATE DATA
-----------
Click Update Data in the app, or run:

      python scripts/update_data.py

The update downloads S&P 500 prices from Yahoo Finance, checks CBOE for the
SPX Put/Call Ratio, prepares the model data, checks previous predictions, and
creates a new prediction when all required data is available.

CBOE may publish its Put/Call data later than market prices. If the latest
ratio is not available, the program waits rather than using an older value.

TRAIN THE MODEL
---------------
To retrain the Random Forest model, run:

      python scripts/train_model.py

The daily update does not retrain the model.

PROJECT FILES
-------------
app.py                  Streamlit application
market_data.py          Market data and feature preparation
model.py                Prediction and prediction results
requirements.txt        Python packages
models/                 Saved Random Forest model and metadata
scripts/                Data update and model training scripts
data/raw/               Collected source data
data/processed/         Features, training data, and prediction history
notebooks/              Project experiments

The model uses 12 features, including the CBOE Put/Call Ratio. Older VIX and
NASDAQ data are preserved for earlier experiments but are not used by the
current app or update process.

The model predicts UP when its UP score is at least 0.50. Otherwise, it
predicts DOWN / FLAT. The scores are not calibrated probabilities. This is an
academic project and is not intended for trading or investment decisions.

No login or credentials are required.
