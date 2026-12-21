"""Page 2: Sales Analytics — Trends, seasonality, promotion/holiday lift tests & discount impact."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from core.analytics import compute_monthly_series, run_welch_comparison
from core.charts import style_fig
from ui.components import ensure_non_empty, format_inr_crore, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Sales Analytics",
    subtitle="Time-series sales velocity, quarterly/weekday seasonality, discount elasticity, and promotion & holiday impact tests.",
    icon="📈",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

granularity = st.radio("Aggregation Granularity", ["Monthly", "Weekly", "Daily"], horizontal=True)
if granularity == "Monthly":
    ts = df.groupby("Month", as_index=False)["Revenue"].sum().rename(columns={"Month": "Period"})
elif granularity == "Weekly":
    ts = df.groupby("Week_Start", as_index=False)["Revenue"].sum().rename(columns={"Week_Start": "Period"})
else:
    ts = df.groupby("Date", as_index=False)["Revenue"].sum().rename(columns={"Date": "Period"})
ts["Revenue_Cr"] = ts["Revenue"] / 1e7
ts["Rolling"] = ts["Revenue_Cr"].rolling(window=3 if granularity == "Monthly" else 7, min_periods=1).mean()

with st.container(border=True):
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(x=ts["Period"], y=ts["Revenue_Cr"], mode="lines", name="Revenue (₹ Cr)", line=dict(color=config.PALETTE["teal"], width=1.8)))
    fig_ts.add_trace(go.Scatter(x=ts["Period"], y=ts["Rolling"], mode="lines", name="Smoothed Trend", line=dict(color=config.PALETTE["navy"], width=2.4)))
    fig_ts.update_yaxes(title_text="₹ Crore")
    style_fig(fig_ts, f"{granularity} Net Revenue Trend", height=320)
    st.plotly_chart(fig_ts, width="stretch")

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow = df.groupby("Day_of_Week", as_index=False)["Revenue"].sum()
        dow["Day_of_Week"] = pd.Categorical(dow["Day_of_Week"], categories=dow_order, ordered=True)
        dow = dow.sort_values("Day_of_Week")
        dow["Revenue_Cr"] = dow["Revenue"] / 1e7
        fig_dow = px.bar(dow, x="Day_of_Week", y="Revenue_Cr", color_discrete_sequence=[config.PALETTE["navy"]], text=dow["Revenue_Cr"].apply(lambda v: f"₹{v:,.0f}"))
        fig_dow.update_traces(textposition="outside")
        fig_dow.update_yaxes(title_text="₹ Crore", range=[0, float(dow["Revenue_Cr"].max()) * 1.18])
        style_fig(fig_dow, "Revenue by Day of Week", height=310)
        st.plotly_chart(fig_dow, width="stretch")
with c2:
    with st.container(border=True):
        qtr = df.groupby("Quarter", as_index=False)["Revenue"].sum().sort_values("Quarter")
        qtr["Revenue_Cr"] = qtr["Revenue"] / 1e7
        fig_q = px.bar(qtr, x="Quarter", y="Revenue_Cr", color_discrete_sequence=[config.PALETTE["teal"]], text=qtr["Revenue_Cr"].apply(lambda v: f"₹{v:,.0f}"))
        fig_q.update_traces(textposition="outside")
        fig_q.update_yaxes(title_text="₹ Crore", range=[0, float(qtr["Revenue_Cr"].max()) * 1.18])
        style_fig(fig_q, "Quarterly Revenue Comparison", height=310)
        st.plotly_chart(fig_q, width="stretch")

c3, c4 = st.columns(2)
with c3:
    with st.container(border=True):
        disc = df.groupby("Discount_Percentage", as_index=False).agg(Avg_Revenue=("Revenue", "mean"), Avg_Units=("Units_Sold", "mean"), Total_Rev_Cr=("Revenue_Cr", "sum"))
        fig_d = px.bar(disc, x="Discount_Percentage", y="Avg_Revenue", color_discrete_sequence=[config.PALETTE["amber"]], text=disc["Avg_Revenue"].apply(lambda v: format_inr_crore(v)))
        fig_d.update_traces(textposition="outside")
        fig_d.update_xaxes(title_text="Discount Tier (%)", type="category")
        fig_d.update_yaxes(title_text="Avg Net Revenue / Order (₹)", range=[0, float(disc["Avg_Revenue"].max()) * 1.2])
        style_fig(fig_d, "Avg Net Revenue per Transaction by Discount Tier", height=310)
        st.plotly_chart(fig_d, width="stretch")
with c4:
    with st.container(border=True):
        monthly = compute_monthly_series(df)
        fig_m = px.bar(monthly, x="Month_Label", y="MoM_Growth_Pct", color=monthly["MoM_Growth_Pct"].apply(lambda v: "Positive" if pd.notna(v) and v >= 0 else "Negative"), color_discrete_map={"Positive": config.PALETTE["emerald"], "Negative": config.PALETTE["rose"]})
        fig_m.update_yaxes(title_text="MoM Growth (%)")
        fig_m.update_xaxes(title_text="")
        style_fig(fig_m, "Month-over-Month Revenue Growth (%)", height=310)
        st.plotly_chart(fig_m, width="stretch")

st.markdown('<div class="ret-sec-title">Statistical Lift Tests (Welch\'s Independent t-Test, α = 0.05)</div>', unsafe_allow_html=True)
t1, t2 = st.columns(2)
promo_test = run_welch_comparison(df, "Promotion_Applied", "Yes", "No", "Revenue")
hol_test = run_welch_comparison(df, "Holiday_Flag", 1, 0, "Revenue")
with t1:
    with st.container(border=True):
        st.markdown("**Promotion Applied: Yes vs No (Net Revenue)**")
        if promo_test["valid"]:
            verdict = "Statistically significant" if promo_test["is_significant"] else "Not statistically significant"
            st.write(f"- **Mean (Promo=Yes):** {format_inr_crore(promo_test['mean_a'])} (n={promo_test['n_a']:,})")
            st.write(f"- **Mean (Promo=No):** {format_inr_crore(promo_test['mean_b'])} (n={promo_test['n_b']:,})")
            st.write(f"- **Difference:** `{promo_test['pct_diff']:+.2f}%` | **t =** `{promo_test['t_stat']:.3f}` | **p =** `{promo_test['p_value']:.4f}` | **Cohen's d =** `{promo_test['cohens_d']:.3f}`")
            st.caption(f"Conclusion: **{verdict}** at α=0.05.")
        else:
            st.info(promo_test["message"])
with t2:
    with st.container(border=True):
        st.markdown("**Holiday Flag: Holiday (1) vs Regular Day (0)**")
        if hol_test["valid"]:
            verdict = "Statistically significant" if hol_test["is_significant"] else "Not statistically significant"
            st.write(f"- **Mean (Holiday):** {format_inr_crore(hol_test['mean_a'])} (n={hol_test['n_a']:,})")
            st.write(f"- **Mean (Regular):** {format_inr_crore(hol_test['mean_b'])} (n={hol_test['n_b']:,})")
            st.write(f"- **Difference:** `{hol_test['pct_diff']:+.2f}%` | **t =** `{hol_test['t_stat']:.3f}` | **p =** `{hol_test['p_value']:.4f}` | **Cohen's d =** `{hol_test['cohens_d']:.3f}`")
            st.caption(f"Conclusion: **{verdict}** at α=0.05.")
        else:
            st.info(hol_test["message"])
