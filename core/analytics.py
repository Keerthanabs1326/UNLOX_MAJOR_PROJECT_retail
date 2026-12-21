"""Executive, Sales, Product, Store, and Customer statistical analytics helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def compute_executive_kpis(df: pd.DataFrame) -> dict[str, Any]:
    total_revenue = float(df["Revenue"].sum())
    gross_sales = float(df["Total_Sales"].sum())
    discount_amount = float(df["Discount_Amount"].sum())
    total_units = int(df["Units_Sold"].sum())
    tx_count = int(len(df))
    aov = total_revenue / tx_count if tx_count > 0 else 0.0
    avg_discount = float(df["Discount_Percentage"].mean()) if tx_count > 0 else 0.0
    avg_rating = float(df["Store_Rating"].mean()) if tx_count > 0 else 0.0
    promo_share = float((df["Promo_Flag"] == 1).mean() * 100.0) if tx_count > 0 else 0.0
    returning_share = float((df["Customer_Type"] == "Returning").mean() * 100.0) if tx_count > 0 else 0.0
    holiday_share = float((df["Holiday_Flag"] == 1).mean() * 100.0) if tx_count > 0 else 0.0
    low_stock_count = int(df["Low_Stock_Flag"].sum())

    return {
        "total_revenue": total_revenue,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "discount_rate_effective": (discount_amount / gross_sales * 100.0) if gross_sales > 0 else 0.0,
        "total_units": total_units,
        "transactions": tx_count,
        "aov": aov,
        "avg_discount": avg_discount,
        "avg_rating": avg_rating,
        "promo_share_pct": promo_share,
        "returning_share_pct": returning_share,
        "holiday_share_pct": holiday_share,
        "low_stock_rows": low_stock_count,
        "num_stores": int(df["Store_Location"].nunique()),
        "num_products": int(df["Product_ID"].nunique()),
        "num_brands": int(df["Brand"].nunique()),
    }


def compute_store_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Store-level scorecard matching revenue, volume, rating, discount, promo & loyalty."""
    if df.empty:
        return pd.DataFrame()
    total_rev = float(df["Revenue"].sum()) or 1.0
    grouped = (
        df.groupby(["Store_ID", "Store_Location", "Region"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Gross_Sales=("Total_Sales", "sum"),
            Discount_Amount=("Discount_Amount", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Transactions=("Product_ID", "count"),
            Avg_Order_Value=("Revenue", "mean"),
            Avg_Store_Rating=("Store_Rating", "mean"),
            Avg_Discount_Pct=("Discount_Percentage", "mean"),
            Promo_Rate_Pct=("Promo_Flag", lambda s: float(s.mean() * 100.0)),
            Returning_Pct=("Customer_Type", lambda s: float((s == "Returning").mean() * 100.0)),
            Avg_Stock=("Stock_On_Hand", "mean"),
        )
    )
    grouped["Revenue_Cr"] = grouped["Revenue"] / 1e7
    grouped["Revenue_Share_Pct"] = grouped["Revenue"] / total_rev * 100.0
    return grouped.sort_values("Revenue", ascending=False).reset_index(drop=True)


def compute_region_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    reg = (
        df.groupby("Region", as_index=False)
        .agg(
            Stores=("Store_Location", "nunique"),
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Transactions=("Product_ID", "count"),
            Avg_Rating=("Store_Rating", "mean"),
            Avg_Discount_Pct=("Discount_Percentage", "mean"),
        )
    )
    reg["Revenue_Cr"] = reg["Revenue"] / 1e7
    reg["Revenue_Per_Store_Cr"] = reg["Revenue_Cr"] / reg["Stores"].clip(lower=1)
    return reg.sort_values("Revenue", ascending=False).reset_index(drop=True)


def compute_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    cat = (
        df.groupby("Product_Category", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Gross_Sales=("Total_Sales", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Transactions=("Product_ID", "count"),
            Avg_Unit_Price=("Unit_Price", "mean"),
            Avg_Discount_Pct=("Discount_Percentage", "mean"),
            Avg_Rating=("Store_Rating", "mean"),
            Avg_Stock=("Stock_On_Hand", "mean"),
        )
    )
    cat["Revenue_Cr"] = cat["Revenue"] / 1e7
    cat["Share_Pct"] = cat["Revenue"] / (cat["Revenue"].sum() or 1.0) * 100.0
    return cat.sort_values("Revenue", ascending=False).reset_index(drop=True)


def compute_brand_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    br = (
        df.groupby("Brand", as_index=False)
        .agg(
            Categories=("Product_Category", "nunique"),
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Transactions=("Product_ID", "count"),
            Avg_Price=("Unit_Price", "mean"),
            Avg_Discount_Pct=("Discount_Percentage", "mean"),
            Avg_Rating=("Store_Rating", "mean"),
        )
    )
    br["Revenue_Cr"] = br["Revenue"] / 1e7
    return br.sort_values("Revenue", ascending=False).reset_index(drop=True)


def run_welch_comparison(
    df: pd.DataFrame,
    group_col: str,
    group_a: Any,
    group_b: Any,
    metric_col: str = "Revenue",
) -> dict[str, Any]:
    """Run Welch's independent two-sample t-test with Cohen's d effect size."""
    a = pd.to_numeric(df.loc[df[group_col] == group_a, metric_col], errors="coerce").dropna().values
    b = pd.to_numeric(df.loc[df[group_col] == group_b, metric_col], errors="coerce").dropna().values
    if len(a) < 5 or len(b) < 5:
        return {
            "valid": False,
            "message": f"Insufficient sample size ({len(a)} vs {len(b)}) for significance testing.",
        }
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    pooled_std = float(np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0))
    cohens_d = float((np.mean(a) - np.mean(b)) / pooled_std) if pooled_std > 0 else 0.0
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    pct_diff = ((mean_a - mean_b) / abs(mean_b) * 100.0) if mean_b != 0 else 0.0
    return {
        "valid": True,
        "group_a": str(group_a),
        "group_b": str(group_b),
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "pct_diff": pct_diff,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "cohens_d": cohens_d,
        "is_significant": bool(p_val < 0.05),
    }


def compute_chi_square_independence(df: pd.DataFrame, col_a: str, col_b: str) -> dict[str, Any]:
    ct = pd.crosstab(df[col_a], df[col_b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return {"valid": False, "message": "Need at least 2 categories in both variables."}
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n = float(ct.values.sum())
    min_dim = min(ct.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0
    return {
        "valid": True,
        "chi2": float(chi2),
        "p_value": float(p_val),
        "dof": int(dof),
        "cramers_v": cramers_v,
        "is_significant": bool(p_val < 0.05),
        "contingency": ct,
    }


def compute_monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    m = (
        df.groupby("Month", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Gross_Sales=("Total_Sales", "sum"),
            Discount_Amount=("Discount_Amount", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Transactions=("Product_ID", "count"),
            Avg_Rating=("Store_Rating", "mean"),
        )
        .sort_values("Month")
        .reset_index(drop=True)
    )
    m["Revenue_Cr"] = m["Revenue"] / 1e7
    m["MoM_Growth_Pct"] = m["Revenue"].pct_change() * 100.0
    m["Month_Label"] = m["Month"].dt.strftime("%b %Y")
    return m
