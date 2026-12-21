# Data Validation Report
## Document & Dataset Inspection — The Data-Driven Social Engagement Initiative

**Audit Date:** 2026-12-21  
**Authoritative Specification:** `Data_Science_Major_Project_December.pdf` (UNLOX Academy, 4 pages)  
**Secondary Supplied File:** `4877028-Retail_Sales_Data (1) (1).xlsx` (copied untouched to `data/external/4877028-Retail_Sales_Data.xlsx`)

---

## 1. Executive Summary — Critical Dataset Mismatch

Inspection of both supplied project files confirms a **fundamental domain mismatch**:

| File | Domain | Expected Role |
|---|---|---|
| `Data_Science_Major_Project_December.pdf` | **Social Media Engagement Analytics** | Authoritative project specification defining 7 core modules (Performance Tracker, Virality Prediction, NLP Sentiment/Relatability, A/B Testing, Recommender, Growth Dashboard, Trend Forecasting). |
| `4877028-Retail_Sales_Data (1) (1).xlsx` | **Indian Multi-Store Retail Sales** | **Incompatible schema.** Contains physical retail point-of-sale transaction records (`Store_ID`, `Product_ID`, `Unit_Price`, `Units_Sold`, `Total_Sales`, `Discount_Percentage`, `Revenue`, `Stock_On_Hand`, `Payment_Mode`, `Store_Rating`). |

**Decision & Safeguards:**
1. The PDF specification is treated as the **single source of truth**.
2. Retail sales columns are **never** mapped to or disguised as social media engagement metrics.
3. The Excel file is preserved unmodified inside `data/external/` for auditability and kept completely isolated from all social analytics tables, models, charts, and KPIs.
4. Automated upload guardrails (`utils/validation.py:detect_retail_schema`) actively detect and reject retail-sales spreadsheets if accidentally uploaded into the dashboard.
5. Clearly labeled **synthetic demonstration datasets** (`data_source = 'synthetic_demo'`) are generated in `data/synthetic/` so every module runs end-to-end immediately, alongside a complete CSV/Excel upload workflow for genuine Instagram/YouTube exports.

---

## 2. Quantitative Audit of `4877028-Retail_Sales_Data (1) (1).xlsx`

Generated programmatically from the actual 6.98 MB workbook (`reports/retail_audit_summary.json`):

- **Worksheets:** `["Sheet1"]` (1 sheet)
- **Dimensions:** **73,000 rows × 19 columns**
- **Missing Values:** **0** across all 19 columns
- **Exact Duplicate Rows:** **0**
- **Date Range:** `2023-01-01` to `2024-12-31` (730 consecutive days; 0 unparseable dates)

### Column Schema & Data Types

| Column | Dtype | Unique / Summary | Notes |
|---|---|---|---|
| `Date` | object (date string) | 2023-01-01 to 2024-12-31 | Mixed display formats (`DD-MM-YYYY`, `MM-DD-YYYY`) |
| `Store_ID` | str | 8 stores (`STR_101`–`STR_108`) | Retail store identifiers |
| `Store_Location` | str | 8 Indian cities (Pune, Chennai, Bangalore, Delhi, Kolkata, Mumbai, Hyderabad, Ahmedabad) | Physical store locations |
| `Product_ID` | str | 998 products | Retail SKU codes |
| `Product_Category` | str | 5 categories (Sports, Home Appliances, Electronics, Fashion, Groceries) | Non-social product taxonomy |
| `Product_Subcategory` | str | 15 subcategories | Retail subcategories |
| `Brand` | str | 20 brands (OnePlus, Adidas, Yonex, Philips, Amul, etc.) | Consumer brands |
| `Unit_Price` | float64 | min `100.11`, mean `25,110.21`, max `49,999.85` | Monetary price |
| `Units_Sold` | int64 | min `1`, mean `24.89`, max `49` | Quantity sold |
| `Total_Sales` | float64 | min `144.70`, mean `626,138.24`, max `2,447,350.08` | Gross sales |
| `Discount_Percentage` | int64 | 0% to 20% (mean `10.01%`) | Pricing discount |
| `Revenue` | float64 | min `123.00`, mean `563,476.48`, max `2,447,350.08` | Net revenue |
| `Customer_Type` | str | Returning (43,782), New (29,218) | Retail buyer type |
| `Payment_Mode` | str | Credit Card, Debit Card, UPI, Cash | Checkout method |
| `Promotion_Applied` | str | No (51,151), Yes (21,849) | Store promo flag |
| `Stock_On_Hand` | int64 | min `50`, mean `274.62`, max `499` | Inventory count |
| `Store_Rating` | float64 | min `3.5`, mean `4.25`, max `5.0` | Store rating |
| `Region` | str | South, West, North, East | Geography |
| `Holiday_Flag` | int64 | 0 / 1 (mean `0.01`) | Holiday indicator |

---

## 3. Why Retail Data Cannot Substitute for Social Engagement Data

| Required Social Metric (PDF Spec) | Equivalent in Retail Excel? |
|---|---|
| `platform`, `content_id`, `content_type` | None (only retail store/product SKUs) |
| `likes`, `comments`, `shares`, `saves` | None (cannot compute Viral Coefficient or Save-to-Share ratio) |
| `impressions`, `reach`, `views`, `retention_rate` | None (cannot compute Engagement Rate) |
| `caption`, `hashtags`, user comments | None (cannot perform NLP Sentiment or Problem-Awareness Relatability analysis) |
| `follower_count`, `follower_growth` | None (cannot model topic-to-follower growth correlations) |

---

## 4. Demonstration Data Provenance & Live Data Onboarding

Because no genuine Instagram/YouTube export or API credentials were provided:
- **Synthetic demo posts:** `data/synthetic/synthetic_social_content.csv` (`320` rows, `data_source='synthetic_demo'`)
- **Synthetic labeled comments:** `data/synthetic/synthetic_audience_comments.csv` (independent Sentiment & Relatability labels)
- **Simulated weekly trends:** `data/synthetic/synthetic_hashtag_trends.csv` (`36` weeks × `8` topics)
- **Example content series (Deliverable E):** `data/synthetic/example_content_series.csv` (*The Unspoken 20s*, 10 episodes)

Users can switch to genuine data anytime via **Data Upload & Management** (CSV/Excel upload) or by configuring official API credentials in `.env` (see `docs/api_integration_guide.md`).
