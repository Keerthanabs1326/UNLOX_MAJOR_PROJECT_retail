"""Page 7: Store Segmentation — K-Means clustering, PCA scatter & segment playbooks."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core.analytics import compute_store_summary
from core.charts import chart_cluster_scatter, style_fig
from core.ml_models import run_store_segmentation
from ui.components import ensure_non_empty, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Store Segmentation",
    subtitle="Unsupervised K-Means clustering grouping stores by revenue, volume, rating, discounting, promotions, and loyalty.",
    icon="🧩",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

store_df = compute_store_summary(df)
if len(store_df) < 3:
    st.warning("At least 3 stores are needed for K-Means clustering. Clear the Store Location / Region filter to include more stores.")
    st.stop()

n_clusters = st.slider("Number of Store Clusters (k)", 2, min(4, len(store_df) - 1), min(3, len(store_df) - 1))

try:
    seg = run_store_segmentation(store_df, n_clusters=n_clusters)
    cdf = seg["clustered_df"]
    prof = seg["profile_df"]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi("Clusters Formed", f"{n_clusters}", f"Across {len(cdf)} stores", "🧩", config.PALETTE["navy"], "#EFF6FF")
    with k2:
        render_kpi("Silhouette Score", f"{seg['silhouette_score']:.3f}", "Cluster separation (-1 to +1)", "📐", config.PALETTE["teal"], "#F0FDFA")
    with k3:
        render_kpi("PCA Variance Captured", f"{seg['pca_var_explained']:.1f}%", "2D projection of 6 standardized metrics", "📊", config.PALETTE["blue"], "#EFF6FF")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        with st.container(border=True):
            st.plotly_chart(chart_cluster_scatter(cdf), width="stretch")
    with c2:
        with st.container(border=True):
            fig_b = px.bar(prof, x="Segment", y="Avg_Revenue_Cr", color="Segment", color_discrete_sequence=config.COLORWAY, text=prof["Avg_Revenue_Cr"].apply(lambda v: f"₹{v:,.1f} Cr"))
            fig_b.update_layout(showlegend=False)
            fig_b.update_traces(textposition="outside")
            fig_b.update_yaxes(title_text="Avg Revenue / Store (₹ Cr)", range=[0, float(prof["Avg_Revenue_Cr"].max()) * 1.2])
            fig_b.update_xaxes(title_text="")
            style_fig(fig_b, "Average Store Revenue by Segment", height=350)
            st.plotly_chart(fig_b, width="stretch")

    with st.container(border=True):
        st.markdown('<div class="ret-sec-title">Segment Profile Averages</div>', unsafe_allow_html=True)
        st.dataframe(
            prof.style.format({
                "Avg_Revenue_Cr": "₹{:,.2f}",
                "Avg_Units": "{:,.0f}",
                "Avg_Rating": "{:.3f}",
                "Avg_Discount_Pct": "{:.2f}%",
                "Avg_Promo_Pct": "{:.1f}%",
                "Avg_Returning_Pct": "{:.1f}%",
            }),
            width="stretch",
            hide_index=True,
        )

    with st.container(border=True):
        st.markdown('<div class="ret-sec-title">Store Assignments</div>', unsafe_allow_html=True)
        disp = cdf[["Store_ID", "Store_Location", "Region", "Segment", "Revenue_Cr", "Units_Sold", "Avg_Store_Rating", "Avg_Discount_Pct", "Promo_Rate_Pct", "Returning_Pct"]].sort_values(["Segment", "Revenue_Cr"], ascending=[True, False])
        st.dataframe(
            disp.style.format({
                "Revenue_Cr": "₹{:,.2f}",
                "Units_Sold": "{:,}",
                "Avg_Store_Rating": "{:.3f}",
                "Avg_Discount_Pct": "{:.2f}%",
                "Promo_Rate_Pct": "{:.1f}%",
                "Returning_Pct": "{:.1f}%",
            }),
            width="stretch",
            hide_index=True,
        )
except Exception as exc:
    st.error(f"Segmentation failed: {exc}")
