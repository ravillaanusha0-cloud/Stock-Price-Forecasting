import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Price Forecasting", page_icon="📈", layout="wide")
st.title("📈 Stock Price Forecasting Dashboard")
st.caption("Random Forest • XGBoost • ARIMA • SARIMAX")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "P734 Datasets.csv")
ARTIFACT_DIR = os.path.join(ROOT, "artifacts")

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.dropna(subset=["Date", "Close"]).drop_duplicates("Date")
    data = data.sort_values("Date").set_index("Date")
    return data

@st.cache_resource
def load_models():
    models = {
        "Random Forest": joblib.load(os.path.join(ARTIFACT_DIR, "random_forest.joblib")),
        "XGBoost": joblib.load(os.path.join(ARTIFACT_DIR, "xgboost.joblib")),
        "ARIMA": joblib.load(os.path.join(ARTIFACT_DIR, "arima.joblib")),
        "SARIMAX": joblib.load(os.path.join(ARTIFACT_DIR, "sarimax.joblib")),
    }
    with open(os.path.join(ARTIFACT_DIR, "metadata.json"), "r") as f:
        metadata = json.load(f)
    return models, metadata

if not os.path.exists(DATA_PATH) or not os.path.exists(ARTIFACT_DIR):
    st.error("Dataset or artifacts not found. Run all notebook cells first and keep the CSV in the project root.")
    st.stop()

df = load_data()
models, metadata = load_models()

c1, c2, c3 = st.columns(3)
c1.metric("Observations", f"{len(df):,}")
c2.metric("First date", str(df.index.min().date()))
c3.metric("Latest Close", f"{df['Close'].iloc[-1]:.2f}")

st.subheader("Historical closing price")
st.line_chart(df["Close"])

st.subheader("Forecast settings")
horizon = st.slider("Forecast horizon (business days)", min_value=5, max_value=60, value=30, step=5)
model_choice = st.multiselect(
    "Models to display",
    ["Random Forest", "XGBoost", "ARIMA", "SARIMAX"],
    default=["Random Forest", "XGBoost", "ARIMA", "SARIMAX"]
)

features = metadata["feature_columns"]

def recursive_forecast(model, close_history, steps):
    history = list(pd.Series(close_history).astype(float).values)
    result = []
    for _ in range(steps):
        row = {}
        for lag in range(1, 8):
            row[f"Lag_{lag}"] = history[-lag]
        row["MA_5"] = float(np.mean(history[-5:]))
        row["MA_10"] = float(np.mean(history[-10:]))
        row["MA_20"] = float(np.mean(history[-20:]))
        x_row = pd.DataFrame([row], columns=features)
        pred = float(model.predict(x_row)[0])
        result.append(pred)
        history.append(pred)
    return result

if st.button("Generate forecast", type="primary"):
    last_date = df.index[-1]
    future_dates = pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon)
    forecast_data = {}

    if "Random Forest" in model_choice:
        forecast_data["Random Forest"] = recursive_forecast(models["Random Forest"], df["Close"], horizon)
    if "XGBoost" in model_choice:
        forecast_data["XGBoost"] = recursive_forecast(models["XGBoost"], df["Close"], horizon)
    if "ARIMA" in model_choice:
        forecast_data["ARIMA"] = np.asarray(models["ARIMA"].forecast(steps=horizon)).tolist()
    if "SARIMAX" in model_choice:
        forecast_data["SARIMAX"] = np.asarray(
            models["SARIMAX"].get_forecast(steps=horizon).predicted_mean
        ).tolist()

    forecast_df = pd.DataFrame(forecast_data, index=future_dates)
    forecast_df.index.name = "Date"
    st.subheader("Forecast values")
    st.dataframe(forecast_df, use_container_width=True)
    st.subheader("Historical and forecast chart")
    chart_data = pd.concat([df["Close"].tail(120).rename("Historical Close"), forecast_df], axis=1)
    st.line_chart(chart_data)
    st.download_button(
        "Download forecast CSV",
        data=forecast_df.to_csv().encode("utf-8"),
        file_name="stock_forecast.csv",
        mime="text/csv"
    )

metrics_path = os.path.join(ARTIFACT_DIR, "model_metrics.csv")
if os.path.exists(metrics_path):
    st.subheader("Held-out test performance")
    st.dataframe(pd.read_csv(metrics_path, index_col=0), use_container_width=True)

st.info("Forecasts are estimates from historical patterns, not guaranteed future prices. Future dates use business days and do not remove exchange holidays.")
