# Retail Analytics & AI Sales Forecasting

Interactive executive analytics, store benchmarking, time-series revenue forecasting, and K-Means store segmentation built on the 73,000-row retail sales dataset (`2023-01-01` to `2024-12-31`, `₹4,113.38 Cr` net revenue).

## Features / Pages

- **Executive Overview** — Net revenue, gross sales, discount leakage, AOV, store & category leaders, monthly trend, regional share.
- **Sales Analytics** — Daily/weekly/monthly trend explorer, weekday & quarterly seasonality, discount elasticity, Welch's t-tests for Promotion & Holiday lift.
- **Product Analytics** — Category → Subcategory treemap, brand leaderboard, price vs volume scatter, top SKUs, low-stock revenue risk alerts.
- **Store Performance** — Best/lowest/highest-rated/top-region KPIs, revenue vs units bubble chart, regional total vs per-store comparison, ratings bar, units bar, Store × Category heatmap, full scorecard.
- **Customer Insights** — New vs Returning economics, payment mode share & monthly trends, category preferences, Welch's t-test & Chi-Square independence test.
- **AI Sales Forecasting** — Backtested comparison of Moving Average, Damped Holt ETS, and Gradient Boosting lag regression (MAE, RMSE, MAPE, 95% prediction band, CSV export).
- **Store Segmentation** — Standardized K-Means clustering + 2D PCA projection with silhouette score & segment profile averages.
- **AI Business Insights** — Strictly data-backed recommendations & downloadable executive brief (`.md`).
- **Data Explorer** — Search/filter/paginate transactions, schema audit, filtered CSV/Excel export, and live custom retail CSV/XLSX upload.

## Run Locally (Windows PowerShell)

```powershell
cd retail_sales_app
pip install -r requirements.txt
python -m streamlit run app.py
```

## Run Automated Tests

```powershell
cd retail_sales_app
python -m pytest -v
```

## Deploy Free to Streamlit Community Cloud

1. Push this repository (including `retail_sales_app/data/retail_sales_cache.parquet`) to GitHub.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick your repo, branch `main`, and **Main file path:** `retail_sales_app/app.py`.
4. Click **Deploy** — the pre-built Parquet cache loads all 73,000 rows in < 0.2s!
