"""Central configuration for Retail Analytics & AI Sales Forecasting."""

from __future__ import annotations

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Fast binary cache generated from the authoritative Excel workbook
PARQUET_CACHE_PATH: Path = DATA_DIR / "retail_sales_cache.parquet"
LOCAL_EXCEL_PATH: Path = DATA_DIR / "4877028-Retail_Sales_Data.xlsx"
PARENT_EXCEL_PATH: Path = BASE_DIR.parent / "data" / "external" / "4877028-Retail_Sales_Data.xlsx"

APP_TITLE: str = "Retail Analytics & AI Sales Forecasting"
APP_SUBTITLE: str = "Executive Intelligence, Store Benchmarking, Forecasting & Clustering"
APP_VERSION: str = "1.0.0"

REQUIRED_RETAIL_COLUMNS: list[str] = [
    "Date",
    "Store_ID",
    "Store_Location",
    "Product_ID",
    "Product_Category",
    "Product_Subcategory",
    "Brand",
    "Unit_Price",
    "Units_Sold",
    "Total_Sales",
    "Discount_Percentage",
    "Revenue",
    "Customer_Type",
    "Payment_Mode",
    "Promotion_Applied",
    "Stock_On_Hand",
    "Store_Rating",
    "Region",
    "Holiday_Flag",
]

# Crisp teal / navy / emerald SaaS analytics palette
PALETTE: dict[str, str] = {
    "navy": "#0F2942",
    "teal": "#0F766E",
    "teal_light": "#14B8A6",
    "emerald": "#059669",
    "blue": "#2563EB",
    "sky": "#0284C7",
    "indigo": "#4338CA",
    "amber": "#D97706",
    "rose": "#E11D48",
    "ink": "#0F172A",
    "slate": "#475569",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
}

REGION_COLORS: dict[str, str] = {
    "North": "#0F2942",
    "South": "#2563EB",
    "West": "#0F766E",
    "East": "#16A34A",
}

COLORWAY: list[str] = [
    "#0F2942",
    "#0F766E",
    "#2563EB",
    "#14B8A6",
    "#16A34A",
    "#D97706",
    "#6366F1",
    "#E11D48",
]

# Custom sequential teal scale for Store × Category heatmaps
TEAL_HEATMAP_SCALE: list[list[float | str]] = [
    [0.0, "#F0FDFA"],
    [0.25, "#99F6E4"],
    [0.5, "#2DD4BF"],
    [0.75, "#0F766E"],
    [1.0, "#0F2942"],
]
