"""Fast, cached dataset loading, validation, feature enrichment, and global filtering."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import config


def _locate_excel_source() -> Path | None:
    if config.LOCAL_EXCEL_PATH.exists():
        return config.LOCAL_EXCEL_PATH
    if config.PARENT_EXCEL_PATH.exists():
        return config.PARENT_EXCEL_PATH
    return None


def enrich_retail_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize types, parse DD-MM-YYYY dates accurately, and compute analytical columns."""
    missing = [c for c in config.REQUIRED_RETAIL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required retail column(s): {', '.join(missing)}")

    out = df.copy()
    # Parse day-first dates safely while respecting already-parsed datetime values
    if not pd.api.types.is_datetime64_any_dtype(out["Date"]):
        parsed = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
        if parsed.isna().any():
            # Secondary fallback for ISO strings if any mixed rows exist
            iso_try = pd.to_datetime(out["Date"], errors="coerce")
            parsed = parsed.fillna(iso_try)
        out["Date"] = parsed
    out = out.dropna(subset=["Date"]).copy()

    num_cols = [
        "Unit_Price",
        "Units_Sold",
        "Total_Sales",
        "Discount_Percentage",
        "Revenue",
        "Stock_On_Hand",
        "Store_Rating",
        "Holiday_Flag",
    ]
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    out["Units_Sold"] = out["Units_Sold"].round().astype(int)
    out["Stock_On_Hand"] = out["Stock_On_Hand"].round().astype(int)
    out["Discount_Percentage"] = out["Discount_Percentage"].round().astype(int)
    out["Holiday_Flag"] = out["Holiday_Flag"].round().astype(int).clip(0, 1)

    str_cols = [
        "Store_ID",
        "Store_Location",
        "Product_ID",
        "Product_Category",
        "Product_Subcategory",
        "Brand",
        "Customer_Type",
        "Payment_Mode",
        "Promotion_Applied",
        "Region",
    ]
    for col in str_cols:
        out[col] = out[col].astype(str).str.strip()

    # Derived financial & calendar metrics
    out["Discount_Amount"] = (out["Total_Sales"] - out["Revenue"]).clip(lower=0.0)
    out["Effective_Unit_Price"] = np.where(
        out["Units_Sold"] > 0, out["Revenue"] / out["Units_Sold"], out["Unit_Price"]
    )
    out["Year"] = out["Date"].dt.year
    out["Month_Num"] = out["Date"].dt.month
    out["Month"] = out["Date"].dt.to_period("M").dt.to_timestamp()
    out["Month_Label"] = out["Date"].dt.strftime("%b %Y")
    out["Quarter"] = out["Date"].dt.year.astype(str) + "-Q" + out["Date"].dt.quarter.astype(str)
    out["Week_Start"] = out["Date"] - pd.to_timedelta(out["Date"].dt.dayofweek, unit="D")
    out["Day_of_Week"] = out["Date"].dt.day_name()
    out["Day_Num"] = out["Date"].dt.dayofweek
    out["Is_Weekend"] = (out["Day_Num"] >= 5).astype(int)
    out["Promo_Flag"] = (out["Promotion_Applied"].str.lower() == "yes").astype(int)
    out["Low_Stock_Flag"] = (out["Stock_On_Hand"] < 100).astype(int)
    out["Revenue_Cr"] = out["Revenue"] / 1e7

    return out.sort_values("Date").reset_index(drop=True)


def build_parquet_cache(force: bool = False) -> Path:
    """Build or refresh the fast Parquet cache from the source Excel workbook."""
    if config.PARQUET_CACHE_PATH.exists() and not force:
        return config.PARQUET_CACHE_PATH
    src = _locate_excel_source()
    if src is None:
        raise FileNotFoundError(
            "Retail Excel workbook not found. Expected at "
            f"'{config.LOCAL_EXCEL_PATH}' or '{config.PARENT_EXCEL_PATH}'."
        )
    raw = pd.read_excel(src)
    enriched = enrich_retail_dataframe(raw)
    enriched.to_parquet(config.PARQUET_CACHE_PATH, index=False)
    return config.PARQUET_CACHE_PATH


@st.cache_data(show_spinner="Loading 73,000 retail transactions...")
def load_default_retail_data() -> pd.DataFrame:
    """Load the enriched default retail dataset (instant via Parquet cache)."""
    if config.PARQUET_CACHE_PATH.exists():
        df = pd.read_parquet(config.PARQUET_CACHE_PATH)
        if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        return df
    path = build_parquet_cache(force=True)
    return pd.read_parquet(path)


def read_uploaded_retail_file(uploaded_file: Any) -> pd.DataFrame:
    """Parse and validate a user-uploaded CSV or Excel retail dataset."""
    name = str(getattr(uploaded_file, "name", "")).lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else None
    buf = io.BytesIO(raw_bytes) if raw_bytes is not None else uploaded_file
    if raw_bytes is None and hasattr(buf, "seek"):
        buf.seek(0)

    if name.endswith(".csv"):
        raw_df = pd.read_csv(buf)
    elif name.endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(buf)
    else:
        raise ValueError(f"Unsupported format for '{name}'. Upload a .csv or .xlsx file.")
    return enrich_retail_dataframe(raw_df)


def get_active_retail_data() -> tuple[pd.DataFrame, str]:
    """Return the active DataFrame (uploaded override if set, else default workbook) and label."""
    if "uploaded_retail_df" in st.session_state and st.session_state["uploaded_retail_df"] is not None:
        return st.session_state["uploaded_retail_df"], st.session_state.get("uploaded_retail_name", "Uploaded Dataset")
    return load_default_retail_data(), "4877028-Retail_Sales_Data.xlsx"


def apply_global_filters(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    """Slice retail dataframe consistently across all dashboard pages."""
    out = df
    date_range = filters.get("date_range")
    if date_range and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        out = out[(out["Date"] >= start_dt) & (out["Date"] <= end_dt)]

    mapping = {
        "regions": "Region",
        "stores": "Store_Location",
        "categories": "Product_Category",
        "brands": "Brand",
        "customer_types": "Customer_Type",
    }
    for key, col in mapping.items():
        selected = filters.get(key)
        if selected:
            out = out[out[col].isin(selected)]

    return out
