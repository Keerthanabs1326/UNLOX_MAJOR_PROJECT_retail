"""Automated pytest suite for Retail Analytics & AI Sales Forecasting."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import config
from core.analytics import (
    compute_category_summary,
    compute_chi_square_independence,
    compute_executive_kpis,
    compute_region_summary,
    compute_store_summary,
    run_welch_comparison,
)
from core.data_loader import apply_global_filters, load_default_retail_data
from core.ml_models import (
    forecast_retail_revenue,
    generate_business_insights,
    run_store_segmentation,
)


@pytest.fixture(scope="module")
def retail_df() -> pd.DataFrame:
    return load_default_retail_data()


def test_parquet_dataset_loaded_accurately(retail_df: pd.DataFrame) -> None:
    assert len(retail_df) == 73000
    assert retail_df["Date"].isna().sum() == 0
    assert retail_df["Date"].min() == pd.Timestamp("2023-01-01")
    assert retail_df["Date"].max() == pd.Timestamp("2024-12-31")
    assert round(retail_df["Revenue"].sum() / 1e7, 2) == 4113.38
    assert retail_df["Store_Location"].nunique() == 8
    assert retail_df["Region"].nunique() == 4
    assert retail_df["Product_Category"].nunique() == 5


def test_global_filters_work(retail_df: pd.DataFrame) -> None:
    f = apply_global_filters(
        retail_df,
        {
            "date_range": (pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-12-31").date()),
            "regions": ["South"],
            "categories": ["Electronics"],
        },
    )
    assert not f.empty
    assert set(f["Region"].unique()) == {"South"}
    assert set(f["Product_Category"].unique()) == {"Electronics"}
    assert f["Date"].min() >= pd.Timestamp("2024-01-01")


def test_analytics_summaries_and_stats(retail_df: pd.DataFrame) -> None:
    kpis = compute_executive_kpis(retail_df)
    assert kpis["transactions"] == 73000
    assert kpis["num_stores"] == 8

    st_df = compute_store_summary(retail_df)
    assert len(st_df) == 8
    assert pytest.approx(st_df["Revenue_Share_Pct"].sum(), rel=1e-3) == 100.0

    reg_df = compute_region_summary(retail_df)
    assert len(reg_df) == 4

    cat_df = compute_category_summary(retail_df)
    assert len(cat_df) == 5

    t_res = run_welch_comparison(retail_df, "Promotion_Applied", "Yes", "No", "Revenue")
    assert t_res["valid"] is True
    assert 0.0 <= t_res["p_value"] <= 1.0

    chi_res = compute_chi_square_independence(retail_df, "Customer_Type", "Payment_Mode")
    assert chi_res["valid"] is True
    assert 0.0 <= chi_res["p_value"] <= 1.0


def test_forecasting_models(retail_df: pd.DataFrame) -> None:
    res = forecast_retail_revenue(retail_df, freq="M", horizon=6, selected_model="auto")
    assert len(res["forecast_df"]) == 6
    assert len(res["metrics_df"]) == 3
    assert (res["forecast_df"]["Upper_Cr"] >= res["forecast_df"]["Lower_Cr"]).all()
    assert res["projected_total_cr"] > 0

    w_res = forecast_retail_revenue(retail_df, freq="W", horizon=12, selected_model="auto")
    assert len(w_res["forecast_df"]) == 12
    assert float(w_res["metrics_df"]["MAPE (%)"].min()) < 15.0
    assert 350.0 < w_res["projected_total_cr"] < 650.0


def test_store_segmentation_and_insights(retail_df: pd.DataFrame) -> None:
    store_df = compute_store_summary(retail_df)
    seg = run_store_segmentation(store_df, n_clusters=3)
    assert len(seg["clustered_df"]) == 8
    assert len(seg["profile_df"]) == 3
    assert -1.0 <= seg["silhouette_score"] <= 1.0

    insights = generate_business_insights(retail_df)
    assert len(insights) >= 5
