# Data Dictionary — Retail Analytics & AI-Powered Sales Forecasting System

**Source Workbook:** `data/4877028-Retail_Sales_Data.xlsx` (referenced in the project specification as `Retail_Sales_Data_Unlox.csv`)  
**Fast Binary Cache:** `data/retail_sales_cache.parquet` (4.26 MB, parsed day-first with 0 NaTs)  
**Coverage:** `2023-01-01` to `2024-12-31` · **73,000 transactions** · **0 missing values** · **0 duplicate rows**

## Core 19 Raw Columns

| # | Column Name | Raw Type | Analytical Type | Description |
|---|-------------|----------|-----------------|-------------|
| 1 | `Date` | `str` (`DD-MM-YYYY`) | `datetime64[ns]` | Transaction date, parsed strictly with `dayfirst=True` (fallback ISO). |
| 2 | `Store_ID` | `str` | Categorical | Unique identifier for each retail store (8 stores). |
| 3 | `Store_Location` | `str` | Categorical | City name: Ahmedabad, Bangalore, Chennai, Delhi, Hyderabad, Kolkata, Mumbai, Pune. |
| 4 | `Product_ID` | `str` | Categorical | Unique SKU identifier. |
| 5 | `Product_Category` | `str` | Categorical | Top-level category: Electronics, Fashion, Groceries, Home Appliances, Sports. |
| 6 | `Product_Subcategory` | `str` | Categorical | Mid-level product grouping (15 subcategories). |
| 7 | `Brand` | `str` | Categorical | Product brand (20 brands). |
| 8 | `Unit_Price` | `float` | Numeric (INR) | List unit price before discount. |
| 9 | `Units_Sold` | `int` | Numeric | Quantity sold in the transaction line item. |
| 10 | `Total_Sales` | `float` | Numeric (INR) | Gross sales value before discount (`Unit_Price × Units_Sold`). |
| 11 | `Discount_Percentage` | `int` | Numeric (%) | Applied percentage discount. |
| 12 | `Revenue` | `float` | Numeric (INR) | Net realized revenue after discount. |
| 13 | `Customer_Type` | `str` | Categorical | Customer loyalty class: `Returning` or `New`. |
| 14 | `Payment_Mode` | `str` | Categorical | Checkout method: `UPI`, `Credit Card`, `Debit Card`, or `Cash`. |
| 15 | `Promotion_Applied` | `str` | Categorical | Whether a campaign promotion was active (`Yes` / `No`). |
| 16 | `Stock_On_Hand` | `int` | Numeric | Store inventory count on hand at transaction time. |
| 17 | `Store_Rating` | `float` | Numeric (1–5) | Customer satisfaction rating associated with the store. |
| 18 | `Region` | `str` | Categorical | Geographic zone: `North`, `South`, `East`, `West`. |
| 19 | `Holiday_Flag` | `int` (`0`/`1`) | Binary | `1` if transaction occurred on a flagged holiday, else `0`. |

## Derived Columns (Computed in `core/data_loader.py`)

| Column Name | Formula / Definition | Purpose |
|-------------|----------------------|---------|
| `Discount_Amount` | `max(Total_Sales - Revenue, 0)` | Tracks rupee discount leakage per order. |
| `Effective_Unit_Price` | `Revenue / Units_Sold` (fallback `Unit_Price`) | Realized unit selling price after discounts. |
| `Year`, `Month_Num`, `Month`, `Month_Label` | Calendar extractions from `Date` | Monthly time-series & seasonality grouping. |
| `Quarter` | `YYYY-QN` | Quarterly performance & seasonality comparisons. |
| `Week_Start` | Monday start of transaction week | Weekly forecasting & trend exploration. |
| `Day_of_Week`, `Day_Num`, `Is_Weekend` | Weekday name, index (0=Mon), Sat/Sun flag | Day-of-week & weekend demand patterns. |
| `Promo_Flag` | `1` if `Promotion_Applied == "Yes"` else `0` | Numeric flag for aggregation & Welch t-tests. |
| `Low_Stock_Flag` | `1` if `Stock_On_Hand < 100` else `0` | Identifies low-stock revenue exposure rows. |
| `Revenue_Cr` | `Revenue / 1e7` | Net revenue expressed in Indian Rupees (Crores). |
