
# Stock Price Forecasting Using Machine Learning and Time Series Analysis

## Project Overview

This project focuses on analyzing historical stock market data and forecasting stock closing prices using Machine Learning and Time Series Forecasting techniques.

The project compares five approaches:

- Naive Baseline
- ARIMA
- SARIMAX
- Random Forest Regressor
- XGBoost Regressor

The objective is to evaluate different forecasting techniques and identify the most effective approach using standard regression metrics.

## Project Objectives

- Analyze historical stock market trends.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Engineer lag and moving-average features.
- Analyze time-series stationarity.
- Apply differencing, ACF and PACF analysis.
- Build and compare Machine Learning models.
- Develop ARIMA and SARIMAX forecasting models.
- Evaluate models using MAE, RMSE, MAPE and R².
- Generate future stock price forecasts.
- Deploy an interactive application using Streamlit.

## Dataset

**Dataset:** P734 Datasets.csv

The dataset contains historical stock market information with the following columns:

| Feature | Description |
|---|---|
| Date | Trading date |
| Open | Opening stock price |
| High | Highest stock price |
| Low | Lowest stock price |
| Close | Closing stock price |
| Adj Close | Adjusted closing price |
| Volume | Trading volume |

The target variable is `Close`.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels
- XGBoost
- Pmdarima
- Jupyter Notebook
- Streamlit
- GitHub

## Project Workflow

1. Data Collection
2. Data Understanding
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis
5. Feature Engineering
6. Train-Test Split (Chronological 80:20)
7. Stationarity Testing
8. Differencing and ACF/PACF Analysis
9. Auto ARIMA
10. Machine Learning Model Development
11. ARIMA and SARIMAX Forecasting
12. Model Evaluation
13. Future Price Forecasting
14. Streamlit Deployment

## Models Implemented

### 1. Naive Baseline

Uses the previous trading day's closing price as the prediction for the next trading day.

### 2. ARIMA

Uses historical closing prices to model time-series patterns and generate forecasts.

### 3. SARIMAX

Extends ARIMA by incorporating seasonal components.

### 4. Random Forest

Uses lagged closing prices and moving-average features to predict stock prices.

### 5. XGBoost

Uses gradient-boosted decision trees for stock price prediction.

## Model Performance

The following results were obtained during model evaluation.

| Model | MAE | RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| Naive Baseline | 2.4814 | 3.4304 | 1.2423 | 0.9869 |
| ARIMA | 2.4851 | 3.4371 | 1.2444 | 0.9869 |
| SARIMAX | 2.4895 | 3.4429 | 1.2471 | 0.9868 |
| Random Forest | 5.0161 | 7.3906 | 2.3481 | 0.9392 |
| XGBoost | 5.5622 | 8.0938 | 2.5846 | 0.9271 |

### Evaluation Summary

The Naive Baseline achieved the strongest overall results across the evaluated metrics.

ARIMA and SARIMAX produced comparable results, while Random Forest and XGBoost showed higher prediction errors.

The results demonstrate that a simple previous-day price benchmark can be highly competitive for this dataset.

## Streamlit Application

The interactive application provides:

- Historical stock price visualization.
- Exploratory data analysis.
- Model performance comparison.
- Forecast visualization.
- Interactive forecasting interface.

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Stock-Price-Forecasting
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch Streamlit

```bash
streamlit run app/streamlit_app.py
```

## Deployment

This application is designed for deployment using Streamlit Community Cloud.

Deployment steps:

1. Upload the project to GitHub.
2. Visit https://share.streamlit.io/
3. Sign in using GitHub.
4. Select the project repository.
5. Choose `app/streamlit_app.py` as the application entry point.
6. Deploy the application.

## Limitations

- Stock prices are influenced by unpredictable market events.
- Historical patterns do not guarantee future performance.
- Forecasts are estimates, not guaranteed future prices.
- Future trading dates may not account for exchange holidays.
- Model performance depends on the dataset and evaluation methodology.

## Disclaimer

This project is developed for educational and analytical purposes only. It does not provide financial advice or guarantee investment returns.

## Author

Anusha Ravilla

Computer Science Graduate | Data Analytics | Data Science | AI/ML
