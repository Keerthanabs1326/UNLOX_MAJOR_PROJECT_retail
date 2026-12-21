# Retail Analytics & AI-Powered Sales Forecasting System

End-to-end **UNLOX Academy Capstone Project** delivering executive retail analytics, multi-store benchmarking, statistical hypothesis testing, backtested time-series revenue forecasting, and K-Means store segmentation on the **73,000-row** retail sales dataset (`2023-01-01` to `2024-12-31`, `₹4,113.38 Cr` net revenue).

## Project Objectives Covered

1. **Multi-store & product-category analysis** — Executive Overview, Product Analytics, and Store Performance scorecards across 8 stores, 4 regions, 5 categories, 15 subcategories, and 20 brands.
2. **Sales patterns, growth drivers & seasonal trends** — Monthly/weekly/daily trends, weekday & quarterly seasonality, discount elasticity, Welch's t-tests (promotion, holiday, customer type), and Chi-Square independence tests.
3. **Time-series revenue forecasting** — Backtested comparison of **Moving Average**, **Damped Holt ETS** (pure-NumPy/SciPy L-BFGS-B), and **Gradient Boosting (Lag)** with MAE, RMSE, MAPE, and widening 95% prediction bands.
4. **Store segmentation** — Standardized **K-Means clustering** with 2D PCA projection, Silhouette score, and segment-level KPI profiles.
5. **Interactive AI dashboard & deliverables** — Clean SaaS BI Streamlit interface with global cross-filtering, live custom CSV/XLSX upload, automated data-backed recommendations, and downloadable PDF report (`reports/Final_Project_Report.pdf`).

## Application Pages (10 Pages)

| Group | Page | Description |
|-------|------|-------------|
| **OVERVIEW** | Executive Overview | Net revenue, gross sales, discount leakage, AOV, store/category leaders, monthly trend, regional share. |
| **ANALYTICS** | Sales Analytics | Daily/weekly/monthly trends, weekday & quarterly seasonality, discount elasticity, Promotion & Holiday Welch t-tests. |
| **ANALYTICS** | Product Analytics | Category → Subcategory treemap, brand leaderboard, price vs volume scatter, top SKUs, low-stock risk alerts. |
| **ANALYTICS** | Store Performance | Best/lowest/highest-rated/top-region KPIs, revenue vs units bubble, regional total vs per-store, ratings, units, Store × Category heatmap, full scorecard. |
| **ANALYTICS** | Customer Insights | New vs Returning economics, payment mode share & trends, category preference, Welch t-test & Chi-Square independence test. |
| **AI & MACHINE LEARNING** | AI Sales Forecasting | Backtested Moving Average, Damped Holt ETS & Gradient Boosting lag regressor with MAE/RMSE/MAPE, 95% band & CSV export. |
| **AI & MACHINE LEARNING** | Store Segmentation | Standardized K-Means clustering + 2D PCA projection, Silhouette score & segment averages. |
| **AI & MACHINE LEARNING** | AI Business Insights | Strictly data-backed prescriptive recommendations & downloadable Markdown brief. |
| **WORKSPACE** | Data Explorer | Search/filter/paginate transactions, schema & quality audit, CSV/XLSX export, live custom retail file upload. |
| **WORKSPACE** | Reports & Downloads | One-click downloads for `Final_Project_Report.pdf`, executive brief, evaluation JSON, data dictionary & figure previews. |

## Project Structure

```text
unlox-major-project/
├── app.py                        # Main Streamlit entrypoint (navigation + global sidebar filters)
├── config.py                     # Central paths, required 19-column schema & visual palette
├── requirements.txt              # Runtime dependencies (lean for Streamlit Community Cloud)
├── .streamlit/config.toml        # Light SaaS theme & server settings
├── core/
│   ├── data_loader.py            # Parquet caching, DD-MM-YYYY date parsing, enrichment & filtering
│   ├── analytics.py              # KPI, store, region, category, brand & SciPy hypothesis tests
│   ├── ml_models.py              # Forecasting backtest, K-Means segmentation & insights engine
│   └── charts.py                 # Reusable Plotly chart builders
├── ui/
│   └── components.py             # Custom SaaS card CSS, headers, KPI cards & formatters
├── pages/                        # All 10 Streamlit multipage views
├── data/
│   ├── 4877028-Retail_Sales_Data.xlsx   # Authoritative raw workbook (73,000 rows × 19 columns)
│   └── retail_sales_cache.parquet       # Pre-built fast cache (4.26 MB)
├── docs/
│   └── data_dictionary.md        # Complete raw + derived column specification
├── reports/
│   ├── Final_Project_Report.pdf  # Generated capstone PDF report
│   ├── retail_executive_brief.md # Generated executive summary
│   ├── model_evaluation_summary.json
│   └── figures/                  # High-DPI Matplotlib/Seaborn figures embedded in PDF
├── scripts/
│   └── generate_report.py        # Reproducible report & figure generator
└── tests/
    └── test_retail_app.py        # Automated pytest suite
```

## Run Locally (Windows PowerShell)

```powershell
# 1. Install runtime dependencies
python -m pip install -r requirements.txt

# 2. Launch the interactive dashboard
python -m streamlit run app.py
```

> Using `python -m streamlit run app.py` works even when Python's `Scripts\` folder is not added to your Windows `PATH`.

## Run Automated Tests

```powershell
python -m pytest -v
```

## Regenerate Report & Figures (Optional)

Requires `matplotlib`, `seaborn`, and `reportlab` installed locally:

```powershell
python -m pip install matplotlib seaborn reportlab
python scripts/generate_report.py
```

## Deploy Free to Streamlit Community Cloud

1. Push this repository (including `data/retail_sales_cache.parquet`) to GitHub:
   ```powershell
   git add .
   git commit -m "Convert project to Retail Analytics & AI Sales Forecasting System"
   git push origin main
   ```
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose your repository, branch `main`, and set **Main file path:** `app.py`.
4. Click **Deploy** — the Parquet cache loads all 73,000 rows in < 0.2s.
