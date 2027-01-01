
import os
import json
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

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

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(APP_DIR)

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
# 2. FIND PROJECT FILES
# ============================================================

def find_project_file(filename):
    """Find a file in the app directory or project directory."""

    possible_paths = [
        os.path.join(APP_DIR, filename),
        os.path.join(PARENT_DIR, filename)
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    return None


def find_artifact(filename):
    """Find an artifact in either possible artifacts folder."""

    possible_paths = [
        os.path.join(APP_DIR, "artifacts", filename),
        os.path.join(PARENT_DIR, "artifacts", filename)
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    return None


# ============================================================
# 3. AURORA PASTEL GLASSMORPHISM THEME
# ============================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap'
);

/* MAIN BACKGROUND */

.stApp {
    background:
        radial-gradient(
            circle at 5% 5%,
            rgba(255, 190, 220, 0.75),
            transparent 32%
        ),
        radial-gradient(
            circle at 95% 5%,
            rgba(180, 215, 255, 0.75),
            transparent 30%
        ),
        radial-gradient(
            circle at 50% 100%,
            rgba(220, 200, 255, 0.65),
            transparent 38%
        ),
        linear-gradient(
            135deg,
            #fff5f8,
            #f2edff,
            #eaf6ff
        );

    color: #392d50;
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

/* HEADINGS */

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #49345f !important;
}

p, label, span {
    color: #554767;
}

/* GLASSMORPHISM SIDEBAR */

[data-testid="stSidebar"] {
    min-width: 285px;
}

[data-testid="stSidebar"] > div:first-child {
    background:
        linear-gradient(
            160deg,
            rgba(255, 220, 240, 0.82),
            rgba(225, 215, 255, 0.82),
            rgba(210, 235, 255, 0.86)
        );

    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);

    border-right: 1px solid rgba(255, 255, 255, 0.75);

    box-shadow:
        8px 0 35px rgba(120, 90, 150, 0.13);
}

/* SIDEBAR BRAND */

.aurora-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 3px;

    background: linear-gradient(
        90deg,
        #9d65d5,
        #ed7eae,
        #659fe0
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sidebar-caption {
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 700;
    color: #896a9e;
}

/* INTERACTIVE NAVIGATION */

[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    font-weight: 700;
    color: #55416b;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 11px 13px;
    border-radius: 13px;
    transition: all 0.25s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.58);
    transform: translateX(4px);
    box-shadow: 0 4px 14px rgba(140, 105, 175, 0.12);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(255, 255, 255, 0.82);
    box-shadow:
        0 5px 16px rgba(140, 105, 175, 0.15);
}

/* SIDEBAR SELECTBOX */

[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.62);
    border: 1px solid rgba(180, 150, 210, 0.35);
    border-radius: 12px;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(180, 150, 210, 0.25);
    padding: 18px;
    border-radius: 18px;
    box-shadow: 0 5px 20px rgba(120, 90, 150, 0.07);
    backdrop-filter: blur(12px);
}

[data-testid="stMetricValue"] {
    color: #7545a5;
    font-weight: 800;
}

[data-testid="stMetricLabel"] {
    color: #79658c;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        105deg,
        #b77be8,
        #f28dbb,
        #83b9ef
    );

    color: white;
    border: none;
    border-radius: 13px;
    min-height: 45px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(180, 120, 210, 0.25);
    color: white;
}

/* DOWNLOAD BUTTON */

.stDownloadButton > button {
    border-radius: 12px;
    border: 1px solid #c49ae5;
    color: #7545a5;
    background: rgba(255, 255, 255, 0.75);
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid rgba(180, 150, 210, 0.25);
    border-radius: 14px;
    overflow: hidden;
}

/* CUSTOM GLASS CARDS */

.glass-card {
    background: rgba(255, 255, 255, 0.58);
    border: 1px solid rgba(255, 255, 255, 0.85);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(120, 90, 150, 0.09);
    backdrop-filter: blur(15px);
}

.glass-caption {
    color: #806b98;
    font-size: 13px;
}

hr {
    border-color: rgba(160, 130, 190, 0.2);
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD DATASET
# ============================================================

@st.cache_data
def load_data():

    possible_files = [
        find_project_file("P734 Datasets.csv"),
        find_project_file("P734 Datasets.xlsx"),
        find_project_file("P734 Datasets.xls")
    ]

    dataset_path = next(
        (path for path in possible_files if path),
        None
    )

    if dataset_path is None:
        raise FileNotFoundError(
            "P734 Datasets.csv, .xlsx or .xls was not found. "
            "Place the dataset in the project folder or app folder."
        )

    # Try CSV first because the supplied .xls dataset
    # may actually contain CSV-formatted text.
    try:
        data = pd.read_csv(dataset_path)

    except Exception:
        data = pd.read_excel(dataset_path)

    date_col = next(
        (
            col for col in [
                "Date", "date", "Datetime", "datetime"
            ]
            if col in data.columns
        ),
        None
    )

    if date_col is not None:

        data[date_col] = pd.to_datetime(
            data[date_col],
            errors="coerce"
        )

        data = data.dropna(subset=[date_col])
        data = data.sort_values(date_col)
        data = data.set_index(date_col)

    # Match the notebook target: Adj Close.
    close_col = next(
        (
            col for col in [
                "Adj Close", "Adj_Close"
            ]
            if col in data.columns
        ),
        None
    )

    if close_col is None:
        raise ValueError(
            "The dataset must contain the 'Adj Close' column "
            "to match the forecasting notebook."
        )

    data[close_col] = pd.to_numeric(
        data[close_col],
        errors="coerce"
    )

    data = data.dropna(subset=[close_col])

    if data.empty:
        raise ValueError("No valid Adj Close values were found.")

    return data, close_col


@st.cache_data
def load_metadata():

    path = find_artifact("metadata.json")

    if path is None:
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# 5. LOAD FORECASTING MODELS
# ============================================================

@st.cache_resource
def load_models():

    loaded_models = {}
    errors = {}

    for model_name, filename in MODEL_FILES.items():
        try:
            model_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=f"artifacts/{filename}",
                repo_type="model"
            )

            loaded_model = joblib.load(model_path)

            # Fail clearly if the downloaded artifact is not the
            # expected estimator / fitted time-series results object.
            if model_name in ["Random Forest", "XGBoost"]:
                if not callable(getattr(loaded_model, "predict", None)):
                    raise TypeError(
                        "The downloaded artifact does not expose predict(). "
                        "Check that the correct trained estimator was uploaded."
                    )
            else:
                has_forecast = (
                    callable(getattr(loaded_model, "forecast", None))
                    or callable(getattr(loaded_model, "get_forecast", None))
                )
                if not has_forecast:
                    raise TypeError(
                        "The downloaded artifact is not a fitted Statsmodels "
                        "results object with forecast support."
                    )

            loaded_models[model_name] = loaded_model

        except Exception as error:
            errors[model_name] = (
                f"{type(error).__name__}: {error}"
            )

    return loaded_models, errors


# ============================================================
# 6. FORECASTING FUNCTIONS
# ============================================================

def create_features(history):

    values = np.asarray(history, dtype=float)

    if len(values) < 20:
        raise ValueError(
            "At least 20 historical values are needed "
            "to calculate the moving averages."
        )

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

    values = list(
        np.asarray(history, dtype=float)
    )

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


def _extract_statistical_forecast(fitted_result, days):
    """
    Request a forecast using an integer horizon. Integer horizons avoid
    asking Statsmodels to construct future dates from an unsupported index.
    """
    days = int(days)

    if callable(getattr(fitted_result, "get_forecast", None)):
        forecast_object = fitted_result.get_forecast(steps=days)
        forecast_values = forecast_object.predicted_mean
    elif callable(getattr(fitted_result, "forecast", None)):
        forecast_values = fitted_result.forecast(steps=days)
    else:
        raise TypeError(
            "The saved time-series artifact has no forecast/get_forecast method."
        )

    values = np.asarray(forecast_values, dtype=float).reshape(-1)

    if len(values) != days:
        raise ValueError(
            f"Statsmodels returned {len(values)} predictions; "
            f"{days} were requested."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("The time-series model returned NaN or infinite predictions.")

    return values


def _refit_statistical_model(model_name, fitted_result, history, days):
    """
    Fallback for older Statsmodels artifacts whose stored date index cannot
    produce an out-of-sample forecast. Refit the same ARIMA/SARIMAX orders
    on the supplied Adj Close history using a simple integer index.
    """
    underlying_model = getattr(fitted_result, "model", None)
    if underlying_model is None:
        raise RuntimeError(
            "The saved artifact does not expose its underlying Statsmodels model."
        )

    order = getattr(underlying_model, "order", None)
    seasonal_order = getattr(
        underlying_model, "seasonal_order", (0, 0, 0, 0)
    )
    trend = getattr(underlying_model, "trend", None)

    if order is None:
        specification = getattr(underlying_model, "_specification", None)
        order = getattr(specification, "order", None)
        seasonal_order = getattr(
            specification, "seasonal_order", seasonal_order
        )

    if order is None:
        raise RuntimeError(
            "Could not read the saved model's ARIMA order. "
            "The model artifact may need to be re-exported."
        )

    values = np.asarray(history, dtype=float).reshape(-1)
    if len(values) < 30:
        raise ValueError(
            "At least 30 historical observations are required to refit "
            "the time-series model safely."
        )

    # A RangeIndex prevents Statsmodels from relying on the original
    # unsupported DatetimeIndex when forecasting.
    integer_indexed_history = pd.Series(
        values,
        index=pd.RangeIndex(start=0, stop=len(values), step=1),
        name="Adj Close"
    )

    if model_name == "ARIMA":
        from statsmodels.tsa.arima.model import ARIMA

        refitted = ARIMA(
            integer_indexed_history,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend
        ).fit()

    elif model_name == "SARIMAX":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        refitted = SARIMAX(
            integer_indexed_history,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=getattr(
                underlying_model, "enforce_stationarity", True
            ),
            enforce_invertibility=getattr(
                underlying_model, "enforce_invertibility", True
            )
        ).fit(disp=False)

    else:
        raise ValueError(f"Unsupported statistical model: {model_name}")

    return _extract_statistical_forecast(refitted, days)


def forecast_statistical(model_name, model, history, days):
    """
    First use the saved fitted model. If its index prevents forecasting,
    refit the same model specification on an integer-indexed history.
    """
    try:
        return _extract_statistical_forecast(model, days)
    except Exception as original_error:
        try:
            return _refit_statistical_model(
                model_name=model_name,
                fitted_result=model,
                history=history,
                days=days
            )
        except Exception as fallback_error:
            raise RuntimeError(
                f"{model_name} forecast failed with the saved artifact "
                f"({type(original_error).__name__}: {original_error}). "
                f"Integer-index refit also failed "
                f"({type(fallback_error).__name__}: {fallback_error})."
            ) from fallback_error


def generate_forecast(
    model_name,
    model,
    history,
    days,
    feature_columns
):

    if model_name in ["Random Forest", "XGBoost"]:
        return forecast_machine_learning(
            model,
            history,
            days,
            feature_columns
        )

    if model_name in ["ARIMA", "SARIMAX"]:
        return forecast_statistical(
            model_name,
            model,
            history,
            days
        )

    raise ValueError("Unsupported forecasting model.")


# ============================================================
# 7. LOAD PROJECT
# ============================================================

try:

    df, target_column = load_data()
    metadata = load_metadata()
    models, model_errors = load_models()

except Exception as error:

    st.error(f"Unable to load project: {error}")
    st.stop()


adj_close_prices = df[target_column].dropna()

if len(adj_close_prices) < 20:
    st.error(
        "At least 20 historical observations are required."
    )
    st.stop()

feature_columns = metadata.get(
    "feature_columns",
    DEFAULT_FEATURES
)

# Verify the expected ML feature names.
if not isinstance(feature_columns, list):
    feature_columns = DEFAULT_FEATURES

missing_features = [
    feature for feature in feature_columns
    if feature not in DEFAULT_FEATURES
]

if missing_features:
    st.error(
        "Unexpected feature names in metadata: "
        + ", ".join(missing_features)
    )
    st.stop()


# ============================================================
# 8. INTERACTIVE GLASS SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="aurora-brand">✦ AURORA</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">'
        'STOCK INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### ✧ Navigation")

    page = st.radio(
        "Choose a page",
        [
            "🏠 Overview",
            "📊 Analytics",
            "🔮 Forecast",
            "📈 Model Performance",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed",
        key="navigation"
    )

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    selected_model = st.selectbox(
        "Select forecasting model",
        list(MODEL_FILES.keys()),
        key="selected_model"
    )

    st.divider()

    st.markdown(
        """
        <div class="glass-caption">
        ✦ Machine Learning<br>
        ✦ Time Series Forecasting<br>
        ✦ Data Analytics
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 9. MAIN HEADER
# ============================================================

st.markdown(
    '<div class="aurora-brand">✦ AURORA</div>',
    unsafe_allow_html=True
)

st.subheader("STOCK INTELLIGENCE")

st.caption(
    "Machine Learning  •  Time Series Forecasting  •  Data Analytics"
)

st.divider()


# ============================================================
# 10. OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.header("Dashboard Overview")

    st.write(
        "Your central workspace for historical stock analysis "
        "and forecasting."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Latest Adj Close",
        f"{adj_close_prices.iloc[-1]:,.2f}"
    )

    c2.metric(
        "Highest Price",
        f"{adj_close_prices.max():,.2f}"
    )

    c3.metric(
        "Lowest Price",
        f"{adj_close_prices.min():,.2f}"
    )

    c4.metric(
        "Total Records",
        f"{len(adj_close_prices):,}"
    )

    st.markdown("### Historical Stock Performance")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=adj_close_prices.index,
            y=adj_close_prices.values,
            mode="lines",
            name="Adj Close",
            line=dict(
                color="#a875d5",
                width=2.5
            ),
            fill="tozeroy",
            fillcolor="rgba(200,138,255,0.10)"
        )
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0.25)",
        plot_bgcolor="rgba(255,255,255,0.15)",
        height=470,
        margin=dict(l=20, r=20, t=25, b=20),
        xaxis_title="Date",
        yaxis_title="Adjusted Closing Price",
        font=dict(color="#554767")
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

elif page == "📊 Analytics":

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
                x=adj_close_prices,
                nbinsx=35,
                marker_color="#b77be8"
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=420,
            title="Adjusted Closing Price Distribution",
            paper_bgcolor="rgba(255,255,255,0.25)",
            font=dict(color="#554767")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tab2:

        returns = adj_close_prices.pct_change() * 100

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=returns.index,
                y=returns,
                mode="lines",
                name="Daily Returns",
                line=dict(
                    color="#ed83b4",
                    width=1.7
                )
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=420,
            title="Daily Percentage Returns",
            paper_bgcolor="rgba(255,255,255,0.25)",
            xaxis_title="Date",
            yaxis_title="Return (%)",
            font=dict(color="#554767")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tab3:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=adj_close_prices.index,
                y=adj_close_prices,
                name="Adj Close",
                line=dict(
                    color="#8062aa",
                    width=2
                )
            )
        )

        for window, color in [
            (5, "#b77be8"),
            (10, "#ed83b4"),
            (20, "#83b9ef")
        ]:

            fig.add_trace(
                go.Scatter(
                    x=adj_close_prices.index,
                    y=adj_close_prices.rolling(window).mean(),
                    name=f"MA {window}",
                    line=dict(
                        color=color,
                        width=1.8
                    )
                )
            )

        fig.update_layout(
            template="plotly_white",
            height=450,
            title="Moving Average Analysis",
            paper_bgcolor="rgba(255,255,255,0.25)",
            xaxis_title="Date",
            yaxis_title="Adjusted Closing Price",
            font=dict(color="#554767")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# 12. FORECAST
# ============================================================

elif page == "🔮 Forecast":

    st.header("Stock Price Forecast")

    st.write(
        "Choose your forecast duration and generate predictions "
        "using one of the four forecasting models."
    )

    st.markdown("### Forecast Configuration")

    duration_col, action_col = st.columns(
        [1, 1],
        gap="large"
    )

    with duration_col:

        selected_days = st.selectbox(
            "Forecast duration",
            [5, 10, 15, 20, 30, 60],
            index=2,
            format_func=lambda x: f"{x} business days",
            key="forecast_duration"
        )

    with action_col:

        st.markdown("<br>", unsafe_allow_html=True)

        generate_button = st.button(
            "✦ Generate Forecast",
            use_container_width=True,
            key="generate_forecast"
        )

    st.caption(
        f"Selected model: {selected_model} | "
        f"Forecast period: {selected_days} business days"
    )

    # Generate only when the user clicks the button.
    if generate_button:

        if selected_model not in models:

            st.session_state.pop(
                "forecast_result",
                None
            )

            st.error(
                f"{selected_model} is unavailable. "
                "Check Model Performance for loading details."
            )

        else:

            try:

                with st.spinner(
                    f"Generating {selected_days}-day forecast..."
                ):

                    predictions = generate_forecast(
                        selected_model,
                        models[selected_model],
                        adj_close_prices.values,
                        selected_days,
                        feature_columns
                    )

                    if len(predictions) != selected_days:
                        raise ValueError(
                            "The model returned an unexpected "
                            "number of predictions."
                        )

                    if not np.all(np.isfinite(predictions)):
                        raise ValueError(
                            "The model returned invalid predictions."
                        )

                    if isinstance(
                        adj_close_prices.index,
                        pd.DatetimeIndex
                    ):

                        future_dates = pd.bdate_range(
                            start=(
                                adj_close_prices.index[-1]
                                + pd.offsets.BDay(1)
                            ),
                            periods=selected_days
                        )

                    else:

                        future_dates = pd.bdate_range(
                            start=pd.Timestamp.today().normalize(),
                            periods=selected_days
                        )

                    result = pd.DataFrame({
                        "Date": future_dates,
                        "Predicted Adj Close": predictions
                    })

                    st.session_state["forecast_result"] = result

                    st.session_state["forecast_model"] = (
                        selected_model
                    )

                    st.session_state["forecast_days"] = (
                        selected_days
                    )

            except Exception as error:

                st.session_state.pop(
                    "forecast_result",
                    None
                )

                st.error(
                    f"Forecast generation failed: {error}"
                )

    # Display previously generated forecast.
    if "forecast_result" in st.session_state:

        result = st.session_state["forecast_result"]

        forecast_model = st.session_state["forecast_model"]
        forecast_days = st.session_state["forecast_days"]

        st.divider()

        st.markdown(
            f"### ✧ {forecast_model} Forecast"
        )

        # Forecast summary and chart side by side.
        summary_col, chart_col = st.columns(
            [0.85, 1.65],
            gap="large"
        )

        with summary_col:

            st.markdown("### Forecast Summary")

            st.metric(
                "Forecast Duration",
                f"{forecast_days} Days"
            )

            st.metric(
                "First Prediction",
                f"{result['Predicted Adj Close'].iloc[0]:,.2f}"
            )

            st.metric(
                "Final Prediction",
                f"{result['Predicted Adj Close'].iloc[-1]:,.2f}"
            )

            st.metric(
                "Average Forecast",
                f"{result['Predicted Adj Close'].mean():,.2f}"
            )

            st.markdown(
                """
                <div class="glass-caption">
                Predictions are generated recursively for
                machine-learning models and directly from
                fitted time-series models for ARIMA/SARIMAX.
                </div>
                """,
                unsafe_allow_html=True
            )

        with chart_col:

            st.markdown("### Forecast Visualization")

            history = adj_close_prices.tail(120)

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=history.index,
                    y=history.values,
                    mode="lines",
                    name="Historical Adj Close",
                    line=dict(
                        color="#a875d5",
                        width=2.5
                    )
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=result["Date"],
                    y=result["Predicted Adj Close"],
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(
                        color="#ed83b4",
                        width=3,
                        dash="dash"
                    ),
                    marker=dict(size=7)
                )
            )

            fig.update_layout(
                template="plotly_white",
                height=430,
                paper_bgcolor="rgba(255,255,255,0.25)",
                plot_bgcolor="rgba(255,255,255,0.15)",
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis_title="Date",
                yaxis_title="Adjusted Closing Price",
                legend=dict(
                    orientation="h",
                    y=1.1
                ),
                font=dict(color="#554767")
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.markdown("### Forecast Values")

        formatted_result = result.copy()

        formatted_result["Predicted Adj Close"] = (
            formatted_result["Predicted Adj Close"].round(2)
        )

        st.dataframe(
            formatted_result,
            hide_index=True,
            use_container_width=True
        )

        csv_data = result.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Forecast CSV",
            data=csv_data,
            file_name="aurora_stock_forecast.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Choose a forecast duration and click "
            "'Generate Forecast' to display your predictions."
        )


# ============================================================
# 13. MODEL PERFORMANCE
# ============================================================

elif page == "📈 Model Performance":

    st.header("Model Performance")

    # Runtime versions help diagnose joblib / scikit-learn /
    # Statsmodels compatibility problems on Streamlit Cloud.
    import sklearn
    import statsmodels

    with st.expander("Deployment environment diagnostics"):
        st.write(f"Python: {os.sys.version.split()[0]}")
        st.write(f"scikit-learn: {sklearn.__version__}")
        st.write(f"statsmodels: {statsmodels.__version__}")
        st.write(f"NumPy: {np.__version__}")
        st.write(f"pandas: {pd.__version__}")
        st.write(f"joblib: {joblib.__version__}")
        try:
            from importlib.metadata import version
            xgboost_version = version("xgboost")
        except Exception:
            xgboost_version = "not installed / unavailable"
        st.write(f"XGBoost package: {xgboost_version}")

    metrics_path = find_artifact("model_metrics.csv")

    if metrics_path:

        try:

            metrics = pd.read_csv(metrics_path)

            st.markdown("### Evaluation Metrics")

            st.dataframe(
                metrics,
                use_container_width=True,
                hide_index=True
            )

            numeric_columns = metrics.select_dtypes(
                include=np.number
            ).columns.tolist()

            if numeric_columns:

                metric_name = st.selectbox(
                    "Select performance metric",
                    numeric_columns
                )

                model_column = metrics.columns[0]

                fig = go.Figure()

                fig.add_trace(
                    go.Bar(
                        x=metrics[model_column].astype(str),
                        y=metrics[metric_name],
                        marker_color="#b77be8"
                    )
                )

                fig.update_layout(
                    template="plotly_white",
                    title=metric_name,
                    height=400,
                    paper_bgcolor="rgba(255,255,255,0.25)",
                    font=dict(color="#554767")
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Unable to read model metrics: {error}"
            )

    else:

        st.warning(
            "model_metrics.csv was not found in the artifacts folder."
        )

    st.divider()

    st.markdown("### Model Loading Status")

    for model_name in MODEL_FILES:

        if model_name in models:

            st.success(
                f"{model_name} — Available"
            )

        else:

            st.error(
                f"{model_name} — Not available"
            )

            if model_name in model_errors:

                with st.expander(
                    f"View {model_name} loading error"
                ):

                    st.code(
                        model_errors[model_name]
                    )


# ============================================================
# 14. ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.header("About Aurora")

    st.write("""
    Aurora Stock Intelligence is a group project focused on
    stock price analysis and forecasting using machine learning,
    time-series modelling, and data analytics.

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

    st.markdown("### Project Data")

    st.write(
        f"Historical observations: {len(adj_close_prices):,}"
    )

    st.write(
        f"Forecast target: {target_column}"
    )

    st.write(
        f"Loaded forecasting models: {len(models)} / 4"
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    "✦ AURORA STOCK INTELLIGENCE  |  "
    "Machine Learning • Time Series Forecasting • Data Analytics"
)
