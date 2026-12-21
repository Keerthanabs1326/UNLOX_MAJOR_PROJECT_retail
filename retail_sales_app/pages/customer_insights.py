"""Page 5: Customer Insights — New vs Returning cohorts, payment modes & statistical tests."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core.analytics import compute_chi_square_independence, run_welch_comparison
from core.charts import style_fig
from ui.components import ensure_non_empty, format_inr_crore, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Customer Insights",
    subtitle="New vs Returning customer economics, payment mode adoption, category preferences, and significance tests.",
    icon="👥",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

ct_agg = (
    df.groupby("Customer_Type", as_index=False)
    .agg(Revenue_Cr=("Revenue_Cr", "sum"), Orders=("Product_ID", "count"), AOV=("Revenue", "mean"), Units=("Units_Sold", "mean"), Avg_Rating=("Store_Rating", "mean"))
)
pm_agg = (
    df.groupby("Payment_Mode", as_index=False)
    .agg(Revenue_Cr=("Revenue_Cr", "sum"), Orders=("Product_ID", "count"), AOV=("Revenue", "mean"))
    .sort_values("Revenue_Cr", ascending=False)
)

ret_row = ct_agg[ct_agg["Customer_Type"] == "Returning"]
new_row = ct_agg[ct_agg["Customer_Type"] == "New"]
top_pm = pm_agg.iloc[0] if not pm_agg.empty else None

k1, k2, k3, k4 = st.columns(4)
with k1:
    ret_share = (float(ret_row["Revenue_Cr"].sum()) / (float(df["Revenue_Cr"].sum()) or 1.0) * 100.0) if not ret_row.empty else 0.0
    render_kpi("Returning Revenue Share", f"{ret_share:.1f}%", f"₹{float(ret_row['Revenue_Cr'].sum()):,.2f} Cr" if not ret_row.empty else "₹0", "🔁", config.PALETTE["teal"], "#F0FDFA")
with k2:
    new_aov = float(new_row["AOV"].iloc[0]) if not new_row.empty else 0.0
    render_kpi("New Customer AOV", format_inr_crore(new_aov), f"{int(new_row['Orders'].iloc[0]):,} orders" if not new_row.empty else "", "🆕", config.PALETTE["blue"], "#EFF6FF")
with k3:
    ret_aov = float(ret_row["AOV"].iloc[0]) if not ret_row.empty else 0.0
    render_kpi("Returning Customer AOV", format_inr_crore(ret_aov), f"{int(ret_row['Orders'].iloc[0]):,} orders" if not ret_row.empty else "", "💎", config.PALETTE["navy"], "#EFF6FF")
with k4:
    render_kpi("Top Payment Mode", str(top_pm["Payment_Mode"]) if top_pm is not None else "-", f"₹{top_pm['Revenue_Cr']:,.2f} Cr" if top_pm is not None else "", "💳", config.PALETTE["emerald"], "#ECFDF5")

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        fig_pm = px.pie(pm_agg, names="Payment_Mode", values="Revenue_Cr", hole=0.5, color_discrete_sequence=config.COLORWAY)
        fig_pm.update_traces(textinfo="label+percent", hovertemplate="%{label}: <b>₹%{value:,.2f} Cr</b> (%{percent})<extra></extra>")
        style_fig(fig_pm, "Revenue Share by Payment Mode", height=320)
        st.plotly_chart(fig_pm, width="stretch")
with c2:
    with st.container(border=True):
        pm_month = df.groupby(["Month", "Payment_Mode"], as_index=False)["Revenue_Cr"].sum()
        fig_pmt = px.line(pm_month, x="Month", y="Revenue_Cr", color="Payment_Mode", color_discrete_sequence=config.COLORWAY)
        fig_pmt.update_yaxes(title_text="Revenue (₹ Cr)")
        style_fig(fig_pmt, "Monthly Payment Mode Revenue Trends", height=320, legend_bottom=True)
        st.plotly_chart(fig_pmt, width="stretch")

c3, c4 = st.columns(2)
with c3:
    with st.container(border=True):
        cat_cust = df.groupby(["Product_Category", "Customer_Type"], as_index=False)["Revenue_Cr"].sum()
        fig_cc = px.bar(cat_cust, x="Product_Category", y="Revenue_Cr", color="Customer_Type", barmode="group", color_discrete_sequence=[config.PALETTE["navy"], config.PALETTE["teal"]])
        fig_cc.update_yaxes(title_text="Revenue (₹ Cr)")
        fig_cc.update_xaxes(title_text="")
        style_fig(fig_cc, "Category Revenue: New vs Returning Customers", height=320)
        st.plotly_chart(fig_cc, width="stretch")
with c4:
    with st.container(border=True):
        st.markdown('<div class="ret-sec-title">Hypothesis Tests</div>', unsafe_allow_html=True)
        wt = run_welch_comparison(df, "Customer_Type", "Returning", "New", "Revenue")
        if wt["valid"]:
            st.markdown("**1. Returning vs New Order Revenue (Welch's t-test)**")
            st.write(f"- Difference: `{wt['pct_diff']:+.2f}%` | t = `{wt['t_stat']:.3f}` | p = `{wt['p_value']:.4f}` | Cohen's d = `{wt['cohens_d']:.3f}`")
            st.caption("Significant" if wt["is_significant"] else "Not statistically significant at α = 0.05.")
        else:
            st.info(wt["message"])

        st.markdown("---")
        cs = compute_chi_square_independence(df, "Customer_Type", "Payment_Mode")
        if cs["valid"]:
            st.markdown("**2. Customer Type × Payment Mode Independence (Chi-Square)**")
            st.write(f"- χ² = `{cs['chi2']:.3f}` (dof={cs['dof']}) | p = `{cs['p_value']:.4f}` | Cramér's V = `{cs['cramers_v']:.4f}`")
            st.caption("Dependent / associated" if cs["is_significant"] else "Independent (no significant preference difference at α = 0.05).")
        else:
            st.info(cs["message"])
