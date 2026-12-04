from io import StringIO
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PRICE_FILE = RAW / "sp500_recent.csv"
PUT_CALL_FILE = RAW / "app_put_call_ratio.csv"

CBOE_URL = "https://www.cboe.com/markets/us/options/market-statistics/daily"
SPX_TABLE_INDEX = 6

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


def update_market_prices(period="10d"):
    RAW.mkdir(parents=True, exist_ok=True)
    prices = yf.Ticker("^GSPC").history(
        period=period,
        interval="1d",
        auto_adjust=False,
        actions=False,
        timeout=30,
    )
    if prices.empty:
        raise RuntimeError("Yahoo Finance returned no S&P 500 data.")

    dates = pd.DatetimeIndex(prices.index)
    if dates.tz is not None:
        dates = dates.tz_convert("America/New_York").tz_localize(None)
    prices.index = dates.normalize()
    prices.index.name = "Date"

    prices = prices[["Open", "High", "Low", "Close", "Volume"]].rename(
        columns={
            "Open": "SP500_Open",
            "High": "SP500_High",
            "Low": "SP500_Low",
            "Close": "SP500_Close",
            "Volume": "SP500_Volume",
        }
    )

    now = pd.Timestamp.now(tz="America/New_York")
    cutoff = now.tz_localize(None).normalize()
    if now.time() < pd.Timestamp("16:15").time():
        cutoff -= pd.Timedelta(days=1)
    prices = prices.loc[prices.index <= cutoff].dropna().sort_index()
    if prices.empty:
        raise RuntimeError("No completed S&P 500 trading session was returned.")

    new_data = prices.reset_index()
    new_data["Date"] = pd.to_datetime(new_data["Date"]).dt.strftime("%Y-%m-%d")

    if PRICE_FILE.exists():
        old_data = pd.read_csv(PRICE_FILE)
        old_data["Date"] = pd.to_datetime(old_data["Date"]).dt.strftime("%Y-%m-%d")
        new_data = pd.concat([old_data, new_data], ignore_index=True)

    new_data = new_data.drop_duplicates("Date", keep="last").sort_values("Date")
    new_data.to_csv(PRICE_FILE, index=False)
    print(f"S&P 500 data saved through {new_data['Date'].iloc[-1]}.")
    return new_data


def get_put_call_ratio(date, session):
    response = session.get(
        CBOE_URL,
        params={"dt": date},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()

    try:
        tables = pd.read_html(StringIO(response.text))
    except ValueError:
        return None

    if len(tables) <= SPX_TABLE_INDEX:
        return None

    table = tables[SPX_TABLE_INDEX].copy()
    if isinstance(table.columns, pd.MultiIndex):
        table.columns = [str(column[-1]).strip() for column in table.columns]
    else:
        table.columns = [str(column).strip() for column in table.columns]

    if not {"Name", "Call", "Put"}.issubset(table.columns):
        raise ValueError(f"Unexpected CBOE table format for {date}.")

    volume = table[table["Name"].astype(str).str.strip().str.upper() == "VOLUME"]
    if len(volume) != 1:
        raise ValueError(f"Could not find the VOLUME row for {date}.")

    calls = float(str(volume.iloc[0]["Call"]).replace(",", ""))
    puts = float(str(volume.iloc[0]["Put"]).replace(",", ""))
    if calls <= 0 or puts < 0:
        raise ValueError(f"Invalid options volume for {date}.")

    return {
        "Date": date,
        "Call_Volume": calls,
        "Put_Volume": puts,
        "Put_Call_Ratio": puts / calls,
    }


def update_put_call_ratio(lookback_sessions=10):
    if not PRICE_FILE.exists():
        raise FileNotFoundError(f"S&P 500 data not found: {PRICE_FILE}")

    prices = pd.read_csv(PRICE_FILE)
    dates = (
        pd.to_datetime(prices["Date"])
        .drop_duplicates()
        .sort_values(ascending=False)
        .head(lookback_sessions)
    )

    columns = ["Date", "Call_Volume", "Put_Volume", "Put_Call_Ratio"]
    if PUT_CALL_FILE.exists():
        existing = pd.read_csv(PUT_CALL_FILE)
        existing["Date"] = pd.to_datetime(existing["Date"]).dt.strftime("%Y-%m-%d")
    else:
        existing = pd.DataFrame(columns=columns)

    completed = set(existing["Date"])
    new_rows = []

    with requests.Session() as session:
        for date in dates:
            date = date.strftime("%Y-%m-%d")
            if date in completed:
                continue

            print(f"Checking CBOE data for {date}...")
            try:
                result = get_put_call_ratio(date, session)
                if result is None:
                    print("CBOE data is not available yet.")
                else:
                    new_rows.append(result)
                    print(f"Put/Call Ratio: {result['Put_Call_Ratio']:.4f}")
            except Exception as error:
                print(f"Could not collect CBOE data for {date}: {error}")
            time.sleep(0.5)

    if new_rows:
        existing = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        existing = existing.drop_duplicates("Date", keep="last").sort_values("Date")
        existing.to_csv(PUT_CALL_FILE, index=False)

    print(f"Put/Call data saved. New observations: {len(new_rows)}.")
    return existing


def combine_data(old, recent, columns):
    data = pd.concat(
        [old[["Date"] + columns], recent[["Date"] + columns]],
        ignore_index=True,
    )
    return data.drop_duplicates("Date", keep="last").sort_values("Date")


def prepare_historical_dataset():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    sp500 = pd.read_csv(RAW / "sp500.csv")
    recent_prices = pd.read_csv(PRICE_FILE).rename(
        columns={
            "SP500_Open": "Open",
            "SP500_High": "High",
            "SP500_Low": "Low",
            "SP500_Close": "Close",
            "SP500_Volume": "Volume",
        }
    )
    put_call_old = pd.read_csv(RAW / "put_call_ratio_daily.csv")
    put_call_recent = pd.read_csv(PUT_CALL_FILE)

    for data in (sp500, recent_prices, put_call_old, put_call_recent):
        data["Date"] = pd.to_datetime(data["Date"], errors="raise").dt.normalize()

    prices = combine_data(
        sp500,
        recent_prices,
        ["Open", "High", "Low", "Close", "Volume"],
    )
    put_call = combine_data(
        put_call_old,
        put_call_recent,
        ["Call_Volume", "Put_Volume", "Put_Call_Ratio"],
    )

    expected_ratio = put_call["Put_Volume"] / put_call["Call_Volume"]
    if not np.allclose(put_call["Put_Call_Ratio"], expected_ratio, rtol=1e-6, atol=1e-8):
        raise ValueError("Put/Call Ratio does not match put volume divided by call volume.")

    previous_close = prices["Close"].shift(1)
    prices["Daily_Return"] = prices["Close"].pct_change(fill_method=None)

    for period in (5, 10, 20):
        average = prices["Close"].rolling(period).mean()
        prices[f"MA{period}"] = average
        prices[f"MA{period}_Ratio"] = prices["Close"] / average - 1

    prices["Momentum5"] = prices["Close"].pct_change(5, fill_method=None)
    prices["Momentum10"] = prices["Close"].pct_change(10, fill_method=None)
    prices["Volatility10"] = prices["Daily_Return"].rolling(10).std()
    prices["Volatility20"] = prices["Daily_Return"].rolling(20).std()

    change = prices["Close"].diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = -change.clip(upper=0).rolling(14).mean()
    prices["RSI"] = 100 - (100 / (1 + gain / loss))
    prices["Overnight_Gap"] = (prices["Open"] - previous_close) / previous_close
    prices["Intraday_Return"] = (prices["Close"] - prices["Open"]) / prices["Open"]

    next_return = prices["Daily_Return"].shift(-1)
    prices["Next_Day_Return"] = next_return
    prices["Target"] = np.where(next_return.notna(), (next_return > 0).astype(int), np.nan)

    combined = prices.merge(put_call, on="Date", how="left", validate="one_to_one")
    feature_history = combined.dropna(subset=FEATURES).copy()
    feature_history["Target"] = feature_history["Target"].astype("Int64")
    feature_history = feature_history.sort_values("Date").reset_index(drop=True)

    training_data = feature_history.dropna(subset=["Target"]).copy()
    training_data["Target"] = training_data["Target"].astype(int)

    feature_history.to_csv(PROCESSED / "app_feature_history.csv", index=False)
    training_data.to_csv(PROCESSED / "app_training_data.csv", index=False)

    print(f"Feature history: {len(feature_history)} rows")
    print(f"Training data: {len(training_data)} rows")
    print(f"Latest feature date: {feature_history['Date'].max().date()}")
    return feature_history, training_data
