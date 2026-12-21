"""Page 6: AI Sales Forecasting — Backtested time-series forecasting with confidence bands."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from core.charts import chart_forecast
from core.ml_models import forecast_retail_revenue
from ui.components import ensure_non_empty, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="AI Sales Forecasting",
    subtitle="Backtested revenue forecasting comparing Moving Average, Damped Holt ETS, and Gradient Boosting lag regression.",
    icon="🔮",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 1.2, 1.2])
    with c1:
        freq_label = st.selectbox("Forecast Frequency", ["Weekly", "Monthly", "Daily"], index=0)
        freq = {"Weekly": "W", "Monthly": "M", "Daily": "D"}[freq_label]
    with c2:
        default_h = 12 if freq == "W" else (6 if freq == "M" else 30)
        max_h = 26 if freq == "W" else (12 if freq == "M" else 60)
        horizon = st.slider(f"Forecast Horizon ({freq_label} periods)", 4, max_h, default_h)
    with c3:
        model_choice = st.selectbox(
            "Forecasting Model",
            ["auto", "Moving Average", "Damped Holt ETS", "Gradient Boosting (Lag)"],
            format_func=lambda x: "Auto-Select Best Backtest MAPE" if x == "auto" else x,
        )

try:
    with st.spinner("Backtesting 3 forecasting models on active slice..."):
        res = forecast_retail_revenue(df, freq=freq, horizon=horizon, selected_model=model_choice)

    metrics_df = res["metrics_df"]
    chosen_row = metrics_df[metrics_df["Model"] == res["chosen_model"]].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Active Model", res["chosen_model"], f"Best backtest: {res['best_model']}", "🤖", config.PALETTE["navy"], "#EFF6FF")
    with k2:
        render_kpi("Projected Total", f"₹{res['projected_total_cr']:,.2f} Cr", f"Next {horizon} {freq_label.lower()} periods", "🔮", config.PALETTE["teal"], "#F0FDFA")
    with k3:
        render_kpi("Holdout MAPE", f"{chosen_row['MAPE (%)']:.2f}%", f"Last {res['test_periods']} periods holdout", "🎯", config.PALETTE["emerald"], "#ECFDF5")
    with k4:
        render_kpi("Holdout RMSE", f"₹{chosen_row['RMSE (₹ Cr)']:,.2f} Cr", f"MAE: ₹{chosen_row['MAE (₹ Cr)']:,.2f} Cr", "📏", config.PALETTE["blue"], "#EFF6FF")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.plotly_chart(chart_forecast(res), width="stretch")

    t1, t2 = st.columns([1.0, 1.3])
    with t1:
        with st.container(border=True):
            st.markdown('<div class="ret-sec-title">Model Backtest Comparison</div>', unsafe_allow_html=True)
            st.dataframe(metrics_df, width="stretch", hide_index=True)
            st.caption("Forecast bands are statistical estimates based on historical volatility, not guaranteed future revenue.")
    with t2:
        with st.container(border=True):
            st.markdown('<div class="ret-sec-title">Forecast Schedule Table</div>', unsafe_allow_html=True)
            fc_disp = res["forecast_df"][["Date", "Forecast_Cr", "Lower_Cr", "Upper_Cr"]].copy()
            fc_disp["Date"] = fc_disp["Date"].dt.strftime("%Y-%m-%d")
            fc_disp.columns = ["Period Start", "Forecast (₹ Cr)", "Lower 95% (₹ Cr)", "Upper 95% (₹ Cr)"]
            st.dataframe(
                fc_disp.style.format({
                    "Forecast (₹ Cr)": "₹{:,.2f}",
                    "Lower 95% (₹ Cr)": "₹{:,.2f}",
                    "Upper 95% (₹ Cr)": "₹{:,.2f}",
                }),
                width="stretch",
                hide_index=True,
                height=240,
            )
            st.download_button(
                "Download Forecast CSV",
                data=fc_disp.to_csv(index=False).encode("utf-8"),
                file_name=f"retail_revenue_forecast_{freq.lower()}_{horizon}p.csv",
                mime="text/csv",
                type="primary",
            )
except Exception as exc:
    st.warning(f"Cannot generate forecast for the current slice: {exc}")
