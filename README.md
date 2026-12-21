# The Data-Driven Social Engagement Initiative

A complete, end-to-end Data Science analytics platform built for the **UNLOX Major Project** (`Data_Science_Major_Project_December.pdf`). It unifies content performance tracking, leakage-free ML virality prediction, NLP sentiment & relatability analysis, statistical A/B testing, prescriptive strategy recommendations, interactive growth visualizations, and time-series trend forecasting in an 11-page **Streamlit** dashboard backed by a **PostgreSQL-compatible SQLite** database.

> **Important Dataset Validation Notice:** The supplied Excel file `4877028-Retail_Sales_Data (1) (1).xlsx` (73,000 rows × 19 columns) contains retail store sales transactions — not social media metrics. It is kept isolated in `data/external/` and never mixed into social analytics. See [docs/data_validation_report.md](docs/data_validation_report.md). All default visuals clearly display a **SYNTHETIC DEMO DATA** badge until you upload genuine Instagram/YouTube CSV exports.

---

## Key Modules Implemented (All 7)

1. **Content Performance Tracker** (`modules/performance_tracker.py`) — CSV/Excel upload, schema validation & retail-mismatch rejection, engagement rate & save-to-share ratios, rankings, IG/YT official API interfaces.
2. **Virality Prediction Engine** (`modules/virality_prediction.py`) — Configurable weighted Viral Coefficient (log1p Min-Max scaling) with leakage-free Logistic Regression, Random Forest, and Gradient Boosting pipelines, CV metrics, confusion matrices, permutation feature importance, and live draft predictor.
3. **Audience Sentiment & Relatability Analyzer** (`modules/sentiment_analysis.py`, `modules/relatability_analysis.py`) — Text cleaning, stopwords (with offline fallback), TextBlob polarity, and independent TF-IDF + Logistic Regression classifiers for **Sentiment** (`Positive`/`Neutral`/`Negative`) vs **Relatability** (`Relatable`/`Neutral`/`Not Relatable`), proving Positive ≠ Relatable.
4. **A/B Testing Framework** (`modules/ab_testing.py`) — Welch's t-test, Mann-Whitney U, and Chi-Square tests with Cohen's d / Cramér's V effect sizes, configurable α, and small-sample warnings.
5. **Engagement Optimization Recommender** (`modules/recommendation_engine.py`) — Evidence-backed recommendations for topics, formats, durations, hooks, caption styles, posting hours, and a downloadable 7-day calendar.
6. **Growth Visualization Dashboard** (`pages/growth.py`) — 11 KPI cards and 12 dynamic Plotly charts synced to date, platform, and topic filters plus Pearson correlation analysis.
7. **Trend Forecasting Module** (`modules/trend_forecasting.py`) — Momentum scoring, moving averages, and Holt damped / Holt-Winters seasonal ETS forecasting with approximate 90% prediction intervals.

---

## Quick Start (Windows / VS Code)

### 1. Create and Activate Virtual Environment (Recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Bootstrap Database, Train Models & Generate Report Assets
*(Optional — the app also auto-seeds on first launch, and pre-trained artifacts are already included.)*
```powershell
python scripts\bootstrap_and_train.py
```

### 4. Launch the Streamlit Dashboard
```powershell
python -m streamlit run app.py
```
Open the URL printed in the terminal (default: `http://localhost:8501`).

### 5. Run Standalone NLP Comment Tagger CLI (PDF Deliverable #3)
```powershell
python scripts\tag_comments.py --text "Literally me at 2am overthinking everything"
python scripts\tag_comments.py --input data\synthetic\synthetic_audience_comments.csv --output data\processed\cleaned_audience_comments.csv
```

### 6. Run Automated Tests
```powershell
python -m pytest -v
```

*(Note: Using `python -m` avoids Windows `PATH` issues if Python's `Scripts\` folder is not added to `PATH`.)*

---

## Project Structure

```text
unlox-major-project/
├── app.py                        # Main Streamlit entrypoint (st.navigation)
├── config.py                     # Central paths, weights, vocabularies & palette
├── requirements.txt              # Python dependencies
├── .env.example                  # Optional API / PostgreSQL environment template
├── .streamlit/config.toml        # Cohesive light SaaS theme
├── data/
│   ├── raw/                      # Untouched archive of user uploads
│   ├── processed/                # Cleaned social content & 7-day calendar CSVs
│   ├── synthetic/                # Clearly labeled synthetic demo CSVs + example series
│   └── external/                 # Isolated retail Excel reference workbook
├── database/
│   ├── schema.sql                # PostgreSQL-compatible SQLite DDL (9 tables)
│   └── db_connection.py          # SQLAlchemy Core DatabaseManager
├── modules/                      # All 7 core analytics engines + preprocessing/reports
├── models/                       # Persisted joblib pipelines & JSON evaluation metadata
├── pages/                        # 11 interactive Streamlit dashboard pages
├── utils/                        # Validation, UI helpers, Plotly chart builders
├── scripts/
│   └── bootstrap_and_train.py    # Reproducible seeding, training & chart generation
├── reports/                      # PDF Final Project Report, JSON audits & PNG figures
├── docs/                         # Data Validation Report, Data Dictionary, API Guide
└── tests/                        # Automated pytest suite
```

## Optional API Credentials
Copy `.env.example` to `.env` to activate live **Instagram Graph API** or **YouTube Data API v3** integration stubs, or to switch `DATABASE_URL` to PostgreSQL. See [docs/api_integration_guide.md](docs/api_integration_guide.md).
