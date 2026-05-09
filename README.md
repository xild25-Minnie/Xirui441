# Promotion-Aware Supplement Sales Forecasting

This project implements a weekly demand forecasting baseline for supplement sales from January 2020 to March 2025. It uses time features, product/category/platform/location identifiers, price, discount, returns, and lagged sales signals to forecast future units and revenue.

## Project Structure

- `data/Supplement_Sales_Weekly_Expanded.csv` - source dataset copied into the project.
- `src/data.py` - data loading and column normalization.
- `src/features.py` - calendar, seasonality, lag, and rolling sales features.
- `src/modeling.py` - LightGBM-first modeling pipeline with sklearn fallback, holdout evaluation, and rolling backtesting.
- `src/forecasting.py` - filter, aggregation, and future what-if forecast logic.
- `train.py` - trains the model and writes metrics/artifacts to `models/`.
- `app.py` - Streamlit web app for filtering, visualization, forecasting, and what-if analysis.

## Setup

```powershell
pip install -r requirements.txt
```

If LightGBM is unavailable, the code automatically uses `HistGradientBoostingRegressor` so the app can still run.

## Train And Evaluate

```powershell
python train.py
```

Outputs:

- `models/forecast_model.joblib`
- `models/metrics.json`
- `models/rolling_backtest.csv`

## Run The App

```powershell
streamlit run app.py
```

The app supports filters for product, category, platform, and location. The sidebar also provides what-if controls for future price changes, discount changes, and returns changes.
