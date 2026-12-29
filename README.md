# 📈 Stock Price Forecasting Dashboard

An interactive stock price forecasting application built using Python, Machine Learning, Time Series Analysis and Streamlit.

The project analyzes historical stock market data and generates future closing-price predictions using four trained forecasting models. It provides an interactive dashboard for exploring historical trends, comparing model performance and viewing future predictions.

## ✨ Key Features

- Interactive stock price dashboard.
- Historical price and market analytics.
- Daily percentage return analysis.
- Forecasting for 12, 30, 60 or custom business days.
- Four trained forecasting models.
- Date-wise future price predictions.
- Model performance comparison.
- Historical data and forecast CSV downloads.
- Interactive charts and data exploration.
- Pastel glassmorphism dashboard design.

## 🤖 Forecasting Models

| Model | Category | Description |
|---|---|---|
| Random Forest | Machine Learning | Ensemble-based regression |
| XGBoost | Machine Learning | Gradient boosting |
| ARIMA | Time Series | Autoregressive integrated moving average |
| SARIMAX | Time Series | Seasonal autoregressive integrated moving average with exogenous variables |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Statsmodels
- Joblib
- Streamlit
- Matplotlib / Streamlit charting
- Jupyter Notebook
- Git and GitHub

## 📊 Machine Learning Features

The machine learning models use historical closing-price information, including:

- Lag features (Lag_1 to Lag_7)
- Moving averages (MA_5, MA_10 and MA_20)

These features help the models learn patterns from historical stock prices.

## 🖥️ Dashboard Pages

1. **Overview:** Latest closing price, historical statistics and price trends.
2. **Analytics:** Historical prices, daily returns, trading volume and searchable records.
3. **Forecast:** Generate predictions and explore date-wise forecast values.
4. **Model Performance:** Compare trained model evaluation metrics.
5. **About Project:** Project methodology, dataset information and limitations.

## 📁 Project Structure

```text
PROJECT 2/
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── arima.joblib
│   ├── sarimax.joblib
│   ├── metadata.json
│   └── model_metrics.csv
│
├── P734 Datasets.csv
├── README.md
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd YOUR_PROJECT_FOLDER
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser.

## 📈 Forecasting Workflow

1. Load and inspect historical stock market data.
2. Prepare historical price features.
3. Train and save forecasting models.
4. Evaluate model performance.
5. Load trained models into the Streamlit application.
6. Generate future price predictions.
7. Visualize predictions and export results.

## ⚠️ Limitations

- Forecast dates represent weekdays and do not automatically exclude exchange holidays.
- Predictions depend on historical data and learned patterns.
- Actual market prices can differ significantly from forecasts.
- This project is intended for educational and analytical purposes, not financial advice.

## 👩‍💻 Author

**Anusha Ravilla**

Computer Science Graduate | Data Analytics | Data Science | AI/ML

GitHub: https://github.com/ravillaanusha0-cloud

Portfolio: https://ravillaanusha0-cloud.github.io/Anusha-Portfolio/

---

⭐ If you find this project interesting, consider exploring the repository and its implementation.
