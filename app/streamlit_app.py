
import os
import json
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

from plotly.subplots import make_subplots
from huggingface_hub import hf_hub_download

warnings.filterwarnings("ignore")

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Aurora | Stock Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(ROOT, "P734 Datasets.csv")
ARTIFACTS_PATH = os.path.join(ROOT, "artifacts")

METADATA_PATH = os.path.join(
    ARTIFACTS_PATH, "metadata.json"
)

METRICS_PATH = os.path.join(
    ARTIFACTS_PATH, "model_metrics.csv"
)

HF_REPO_ID = "ravillaanusha/Stock-Price-Forecasting"

MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "ARIMA": "arima.joblib",
    "SARIMAX": "sarimax.joblib"
}

DEFAULT_FEATURES = [
    "Lag_1", "Lag_2", "Lag_3", "Lag_4",
    "Lag_5", "Lag_6", "Lag_7",
    "MA_5", "MA_10", "MA_20"
]

# ============================================================
# 2. PROFESSIONAL AURORA THEME
# ============================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap'
);

.stApp {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(137, 76, 219, 0.22),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 20%,
            rgba(226, 74, 160, 0.15),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            #0c0a1a,
            #17102c,
            #10172c
        );

    color: #f5efff;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1550px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f7edff !important;
}

p, label, span {
    color: #ded2f3;
}

[data-testid="stSidebar"] {
    min-width: 285px;
}

[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(
        160deg,
        #201438,
        #15152e 60%,
        #19132d
    );
    border-right: 1px solid rgba(220,180,255,0.18);
    box-shadow: 8px 0 35px rgba(0,0,0,0.3);
}

[data-testid="stSidebar"] .stMarkdown {
    color: #f4eaff;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 11px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(187,134,252,0.18);
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(220,190,255,0.14);
    padding: 17px;
    border-radius: 16px;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #cdb9e9;
}

.stButton > button {
    background: linear-gradient(
        105deg,
        #9147d8,
        #d94f9c,
        #6579e8
    );
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(190,120,255,0.3);
    color: white;
}

.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #ad7be7;
    color: #f1ddff;
    background: rgba(150,90,210,0.13);
}

div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.07);
    border-color: rgba(220,190,255,0.2);
    border-radius: 10px;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(220,190,255,0.17);
    border-radius: 13px;
    overflow: hidden;
}

hr {
    border-color: rgba(220,190,255,0.15);
}

.aurora-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 3px;
    background: linear-gradient(
        90deg,
        #d9a3ff,
        #ff8bc8,
        #91bdff
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.aurora-card {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(220,190,255,0.15);
    border-radius: 16px;
    padding: 20px;
}

.small-caption {
    color: #bba9d7;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    date_col = next(
        (
            col for col in
            ["Date", "date", "Datetime", "datetime"]
            if col in data.columns
        ),
        None
    )

    if date_col:
        data[date_col] = pd.to_datetime(
            data[date_col], errors="coerce"
        )
        data = data.dropna(subset=[date_col])
        data = data.sort_values(date_col)
        data = data.set_index(date_col)

    close_col = next(
        (
            col for col in
            ["Close", "close", "Adj Close",
             "Adj_Close", "Closing Price"]
            if col in data.columns
        ),
        None
    )

    if close_col is None:
        raise ValueError(
            "Closing price column was not found."
        )

    data[close_col] = pd.to_numeric(
        data[close_col], errors="coerce"
    )

    data = data.dropna(subset=[close_col])

    return data, close_col


@st.cache_data
def load_metadata():

    if os.path.exists(METADATA_PATH):

        with open(METADATA_PATH, "r") as f:
            return json.load(f)

    return {}


# ============================================================
# 4. LOAD FORECASTING MODELS
# ============================================================

@st.cache_resource
def load_models():

    loaded = {}
    errors = {}

    for name, filename in MODEL_FILES.items():

        try:

            path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=f"artifacts/{filename}",
                repo_type="model"
            )

            loaded[name] = joblib.load(path)

        except Exception as error:

            errors[name] = str(error)

    return loaded, errors


# ============================================================
# 5. FORECASTING FUNCTIONS
# ============================================================

def create_features(history):

    values = np.asarray(history, dtype=float)

    features = {}

    for lag in range(1, 8):
        features[f"Lag_{lag}"] = values[-lag]

    features["MA_5"] = np.mean(values[-5:])
    features["MA_10"] = np.mean(values[-10:])
    features["MA_20"] = np.mean(values[-20:])

    return features


def forecast_machine_learning(
    model,
    history,
    days,
    feature_columns
):

    values = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(days):

        features = create_features(values)

        input_df = pd.DataFrame([
            {
                column: features[column]
                for column in feature_columns
            }
        ])

        prediction = float(
            np.asarray(
                model.predict(input_df)
            ).reshape(-1)[0]
        )

        predictions.append(prediction)
        values.append(prediction)

    return np.asarray(predictions)


def generate_forecast(
    name,
    model,
    history,
    days,
    feature_columns
):

    if name in ["Random Forest", "XGBoost"]:

        return forecast_machine_learning(
            model,
            history,
            days,
            feature_columns
        )

    if name == "ARIMA":

        return np.asarray(
            model.forecast(steps=days),
            dtype=float
        )

    if name == "SARIMAX":

        return np.asarray(
            model.get_forecast(
                steps=days
            ).predicted_mean,
            dtype=float
        )

    raise ValueError("Unsupported forecasting model.")


# ============================================================
# 6. LOAD PROJECT
# ============================================================

try:

    df, close_col = load_data()
    metadata = load_metadata()
    models, model_errors = load_models()

except Exception as error:

    st.error(f"Unable to load project: {error}")
    st.stop()


close_prices = df[close_col].dropna()

if len(close_prices) < 20:
    st.error("At least 20 historical observations are required.")
    st.stop()

feature_columns = metadata.get(
    "feature_columns",
    DEFAULT_FEATURES
)

# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="aurora-brand">✦ AURORA</div>',
        unsafe_allow_html=True
    )

    st.caption("STOCK INTELLIGENCE")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Analytics",
            "Forecast",
            "Model Performance",
            "About Project"
        ],
        label_visibility="collapsed",
        key="navigation"
    )

    st.divider()

    st.markdown("### Forecast Settings")

    selected_model = st.selectbox(
        "Forecasting model",
        list(MODEL_FILES.keys()),
        key="selected_model"
    )

    selected_days = st.selectbox(
        "Forecast duration",
        [5, 10, 15, 20, 30, 60],
        index=2,
        format_func=lambda x: f"{x} business days",
        key="selected_days"
    )

    generate_button = st.button(
        "✦ Generate Forecast",
        use_container_width=True,
        key="forecast_action"
    )

    st.divider()

    st.caption("Machine Learning")
    st.caption("Time Series Forecasting")
    st.caption("Data Analytics")

# ============================================================
# 8. HEADER
# ============================================================

st.title("✦ AURORA")

st.subheader("STOCK INTELLIGENCE")

st.caption(
    "Machine Learning  •  Time Series Forecasting  •  Data Analytics"
)

st.divider()

# ============================================================
# 9. FORECAST ACTION
# ============================================================

if generate_button:

    if selected_model not in models:

        st.session_state.pop("forecast_result", None)

        st.error(
            f"{selected_model} is unavailable. "
            "Check the model loading status."
        )

    else:

        try:

            with st.spinner("Generating stock forecast..."):

                predictions = generate_forecast(
                    selected_model,
                    models[selected_model],
                    close_prices.values,
                    selected_days,
                    feature_columns
                )

                future_dates = pd.bdate_range(
                    start=pd.Timestamp(close_prices.index[-1])
                    + pd.offsets.BDay(1),
                    periods=selected_days
                )

                result = pd.DataFrame({
                    "Date": future_dates,
                    "Predicted Closing Price": predictions
                })

                st.session_state["forecast_result"] = result
                st.session_state["forecast_model"] = selected_model
                st.session_state["forecast_days"] = selected_days

        except Exception as error:

            st.error(f"Forecast failed: {error}")

# ============================================================
# 10. OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Dashboard Overview")

    st.write(
        "Your central workspace for historical stock analysis "
        "and forecasting."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Latest Closing Price",
        f"${close_prices.iloc[-1]:,.2f}"
    )

    c2.metric(
        "Highest Price",
        f"${close_prices.max():,.2f}"
    )

    c3.metric(
        "Lowest Price",
        f"${close_prices.min():,.2f}"
    )

    c4.metric(
        "Total Records",
        f"{len(close_prices):,}"
    )

    st.markdown("### Historical Stock Performance")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=close_prices.index,
            y=close_prices.values,
            mode="lines",
            name="Closing Price",
            line=dict(
                color="#c88aff",
                width=2.5
            ),
            fill="tozeroy",
            fillcolor="rgba(200,138,255,0.07)"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=470,
        margin=dict(l=20, r=20, t=25, b=20),
        xaxis_title="Date",
        yaxis_title="Closing Price"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### Latest Market Records")

    st.dataframe(
        df.tail(10),
        use_container_width=True
    )

# ============================================================
# 11. ANALYTICS
# ============================================================

elif page == "Analytics":

    st.header("Market Analytics")

    tab1, tab2, tab3 = st.tabs([
        "Price Distribution",
        "Daily Returns",
        "Moving Averages"
    ])

    with tab1:

        fig = go.Figure()

        fig.add_trace(
            go.Histogram(
                x=close_prices,
                nbinsx=35,
                marker_color="#c88aff"
            )
        )

        fig.update_layout(
            template="plotly_dark",
            height=420,
            title="Closing Price Distribution",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab2:

        returns = close_prices.pct_change() * 100

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=returns.index,
                y=returns,
                mode="lines",
                name="Daily Returns",
                line=dict(
                    color="#ff85c1",
                    width=1.5
                )
            )
        )

        fig.update_layout(
            template="plotly_dark",
            height=420,
            title="Daily Percentage Returns",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab3:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=close_prices.index,
                y=close_prices,
                name="Closing Price",
                line=dict(color="#ffffff", width=2)
            )
        )

        for window, color in [
            (5, "#c88aff"),
            (10, "#ff85c1"),
            (20, "#82b7ff")
        ]:

            fig.add_trace(
                go.Scatter(
                    x=close_prices.index,
                    y=close_prices.rolling(window).mean(),
                    name=f"MA {window}",
                    line=dict(color=color, width=1.7)
                )
            )

        fig.update_layout(
            template="plotly_dark",
            height=450,
            title="Moving Average Analysis",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 12. FORECAST
# ============================================================

elif page == "Forecast":

    st.header("Stock Price Forecast")

    st.write(
        "Configure the forecasting model and forecast duration "
        "from the sidebar, then generate your predictions."
    )

    if "forecast_result" not in st.session_state:

        st.info(
            "Select a forecasting model and number of business "
            "days from the sidebar. Click Generate Forecast to begin."
        )

    else:

        result = st.session_state["forecast_result"]

        st.markdown(
            f"### {st.session_state['forecast_model']} Forecast"
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "First Prediction",
            f"${result.iloc[0, 1]:,.2f}"
        )

        m2.metric(
            "Final Prediction",
            f"${result.iloc[-1, 1]:,.2f}"
        )

        m3.metric(
            "Average Forecast",
            f"${result.iloc[:, 1].mean():,.2f}"
        )

        st.divider()

        chart_col, values_col = st.columns(
            [1.65, 1],
            gap="large"
        )

        with chart_col:

            st.markdown("### Forecast Visualization")

            history = close_prices.tail(120)

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=history.index,
                    y=history.values,
                    mode="lines",
                    name="Historical",
                    line=dict(
                        color="#bd83ff",
                        width=2.5
                    )
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=result["Date"],
                    y=result["Predicted Closing Price"],
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(
                        color="#ff80bd",
                        width=3,
                        dash="dash"
                    ),
                    marker=dict(size=7)
                )
            )

            fig.update_layout(
                template="plotly_dark",
                height=460,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis_title="Date",
                yaxis_title="Closing Price",
                legend=dict(orientation="h", y=1.1)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with values_col:

            st.markdown("### Forecast Values")

            formatted = result.copy()

            formatted["Predicted Closing Price"] = (
                formatted["Predicted Closing Price"].round(2)
            )

            st.dataframe(
                formatted,
                hide_index=True,
                use_container_width=True,
                height=460
            )

            csv = result.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Forecast CSV",
                data=csv,
                file_name="aurora_forecast.csv",
                mime="text/csv",
                use_container_width=True
            )

# ============================================================
# 13. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("Model Performance")

    if os.path.exists(METRICS_PATH):

        metrics = pd.read_csv(METRICS_PATH)

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

        numeric_cols = metrics.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_cols:

            metric_name = st.selectbox(
                "Select performance metric",
                numeric_cols
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=metrics.iloc[:, 0].astype(str),
                    y=metrics[metric_name],
                    marker_color="#bb83ff"
                )
            )

            fig.update_layout(
                template="plotly_dark",
                title=metric_name,
                height=400,
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning("Model metrics file was not found.")

    st.markdown("### Model Loading Status")

    for name in MODEL_FILES:

        if name in models:
            st.success(f"{name} — Available")
        else:
            st.error(f"{name} — Not available")

            if name in model_errors:
                with st.expander("View loading error"):
                    st.code(model_errors[name])

# ============================================================
# 14. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.header("About Aurora")

    st.write("""
    Aurora Stock Intelligence is a group project focused on
    stock price analysis and forecasting using machine learning,
    time series modelling, and data analytics.

    The application combines historical market data,
    interactive visualizations, forecasting algorithms,
    and model performance evaluation in one dashboard.
    """)

    st.markdown("### Forecasting Models")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        **Machine Learning**

        - Random Forest
        - XGBoost
        """)

    with col2:

        st.markdown("""
        **Time Series**

        - ARIMA
        - SARIMAX
        """)

    st.markdown("### Technology Stack")

    st.write("""
    Python • Streamlit • Pandas • NumPy • Scikit-learn
    • XGBoost • Statsmodels • Plotly • Hugging Face
    """)

# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    "✦ AURORA STOCK INTELLIGENCE  |  "
    "Machine Learning • Time Series Forecasting • Data Analytics"
)
