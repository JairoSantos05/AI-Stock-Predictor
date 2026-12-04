from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="S&P 500 Predictor", layout="wide")
st.title("S&P 500 Direction Predictor")
st.caption("A Random Forest model that predicts the direction of the next trading session.")


def read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_market_data():
    old = read_csv(RAW / "sp500.csv")
    recent = read_csv(RAW / "sp500_recent.csv")

    if not old.empty:
        old = old[["Date", "Open", "High", "Low", "Close", "Volume"]]
    if not recent.empty:
        recent = recent.rename(
            columns={
                "SP500_Open": "Open",
                "SP500_High": "High",
                "SP500_Low": "Low",
                "SP500_Close": "Close",
                "SP500_Volume": "Volume",
            }
        )
        recent = recent[["Date", "Open", "High", "Low", "Close", "Volume"]]

    market = pd.concat([old, recent], ignore_index=True)
    if market.empty:
        return market

    market["Date"] = pd.to_datetime(market["Date"], errors="coerce")
    return (
        market.dropna(subset=["Date", "Close"])
        .drop_duplicates("Date", keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )


market = load_market_data()
put_call = read_csv(RAW / "app_put_call_ratio.csv")
predictions = read_csv(PROCESSED / "predictions.csv")

if not put_call.empty:
    put_call["Date"] = pd.to_datetime(put_call["Date"], errors="coerce")
    put_call = put_call.dropna(subset=["Date"]).sort_values("Date")

if not predictions.empty:
    predictions["prediction_date"] = pd.to_datetime(
        predictions["prediction_date"], errors="coerce"
    )
    predictions = predictions.dropna(subset=["prediction_date"]).sort_values(
        "prediction_date"
    )

update_col, _ = st.columns([1, 5])
with update_col:
    if st.button("Update Data"):
        with st.spinner("Updating market data and predictions..."):
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "update_data.py")],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        st.session_state["update_output"] = (result.stdout + "\n" + result.stderr).strip()
        st.session_state["update_ok"] = result.returncode == 0
        st.rerun()

if "update_ok" in st.session_state:
    if st.session_state["update_ok"]:
        st.success("Data update finished.")
    else:
        st.error("Data update failed. See update details below.")
    with st.expander("Update details"):
        st.code(st.session_state.get("update_output", "No output was recorded."))

market_tab, prediction_tab, history_tab = st.tabs(
    ["Market Overview", "Prediction", "Prediction History"]
)

with market_tab:
    st.subheader("Current Market")
    if market.empty:
        st.info("No S&P 500 data is available yet. Select Update Data to download it.")
    else:
        latest = market.iloc[-1]
        change = None
        if len(market) > 1:
            change = (latest["Close"] / market.iloc[-2]["Close"] - 1) * 100

        price_col, ratio_col = st.columns(2)
        price_col.metric(
            "S&P 500 Close",
            f"{latest['Close']:,.2f}",
            f"{change:+.2f}%" if change is not None else None,
        )

        if not put_call.empty:
            latest_ratio = put_call.iloc[-1]
            ratio_col.metric("Put/Call Ratio", f"{latest_ratio['Put_Call_Ratio']:.2f}")
            st.caption(
                f"S&P 500 data through {latest['Date']:%b %d, %Y} · "
                f"Put/Call data through {latest_ratio['Date']:%b %d, %Y}"
            )
        else:
            ratio_col.metric("Put/Call Ratio", "Unavailable")
            st.caption(f"S&P 500 data through {latest['Date']:%b %d, %Y}")

        st.line_chart(market.set_index("Date")["Close"].tail(90), height=300)

with prediction_tab:
    st.subheader("Next-Session Prediction")
    if predictions.empty:
        st.info("No prediction is available yet. Select Update Data to create one.")
    else:
        latest_prediction = predictions.iloc[-1]
        prediction_date = latest_prediction["prediction_date"].strftime("%b %d, %Y")

        direction_col, up_col, down_col = st.columns(3)
        direction_col.metric("Predicted Direction", latest_prediction["predicted_direction"])
        up_col.metric("UP Score", f"{float(latest_prediction['up_score']):.1%}")
        down_col.metric("DOWN / FLAT Score", f"{float(latest_prediction['down_score']):.1%}")

        st.caption(f"Based on market data through {prediction_date}.")
        st.caption("Scores are model outputs, not calibrated probabilities.")

        if latest_prediction["status"] == "PENDING":
            st.info("Waiting for the next market session to finish.")
        elif latest_prediction["status"] == "EVALUATED":
            correct = str(latest_prediction.get("correct", "")).lower() in ("true", "1")
            if correct:
                st.success("This prediction was correct.")
            else:
                st.warning("This prediction was incorrect.")

with history_tab:
    st.subheader("Prediction History")
    if predictions.empty:
        st.info("There are no saved predictions yet.")
    else:
        evaluated = predictions[predictions["status"] == "EVALUATED"].copy()
        if not evaluated.empty:
            correct = evaluated["correct"].astype(str).str.lower().map(
                {"true": True, "false": False, "1": True, "0": False}
            )
            accuracy = correct.mean()
            st.metric("Historical Accuracy", f"{accuracy:.1%}", f"{correct.notna().sum()} evaluated predictions")

        history = predictions.sort_values("prediction_date", ascending=False).head(25).copy()
        history["prediction_date"] = history["prediction_date"].dt.strftime("%b %d, %Y")
        history["correct"] = history["correct"].astype(str).str.lower().map(
            {"true": "Yes", "false": "No", "1": "Yes", "0": "No", "nan": ""}
        ).fillna("")
        history = history.rename(
            columns={
                "prediction_date": "Date",
                "predicted_direction": "Prediction",
                "actual_direction": "Actual Direction",
                "status": "Status",
                "correct": "Correct",
            }
        )
        st.dataframe(
            history[["Date", "Prediction", "Actual Direction", "Status", "Correct"]],
            hide_index=True,
            use_container_width=True,
        )
