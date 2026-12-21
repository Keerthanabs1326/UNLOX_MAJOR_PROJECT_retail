"""Page 9: Data Explorer — Search/inspect transactions, export filtered CSV/Excel & upload custom file."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

import config
from core.data_loader import read_uploaded_retail_file
from ui.components import ensure_non_empty, render_header

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
source_name: str = st.session_state.get("retail_source_name", "4877028-Retail_Sales_Data.xlsx")

render_header(
    title="Data Explorer",
    subtitle="Inspect filtered retail transactions, audit schema & summary statistics, export slices, or upload a newer retail CSV/XLSX.",
    icon="🗂️",
    filtered_df=df,
)

tab_browse, tab_profile, tab_upload = st.tabs(["Browse & Export", "Schema & Quality Audit", "Upload Custom Retail File"])

with tab_browse:
    if ensure_non_empty(df):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            search = st.text_input("Search Store, Product ID, Brand, or Subcategory", placeholder="e.g., PRD_072, Apple, Mumbai")
        with c2:
            rows_show = st.selectbox("Rows to Display", [100, 250, 500, 1000], index=0)
        with c3:
            sort_col = st.selectbox("Sort By", ["Date", "Revenue", "Units_Sold", "Discount_Percentage", "Store_Rating"])

        view = df
        if search.strip():
            q = search.strip().lower()
            mask = (
                view["Store_Location"].str.lower().str.contains(q, na=False)
                | view["Product_ID"].str.lower().str.contains(q, na=False)
                | view["Brand"].str.lower().str.contains(q, na=False)
                | view["Product_Subcategory"].str.lower().str.contains(q, na=False)
            )
            view = view[mask]

        view_sorted = view.sort_values(sort_col, ascending=(sort_col == "Date")).head(rows_show)
        display_cols = [c for c in config.REQUIRED_RETAIL_COLUMNS if c in view_sorted.columns]
        st.caption(f"Showing **{len(view_sorted):,}** of **{len(view):,}** matching transactions (source: `{source_name}`).")
        st.dataframe(view_sorted[display_cols], width="stretch", hide_index=True, height=400)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Filtered Slice (.csv)",
                data=view[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="filtered_retail_sales.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
        with d2:
            sample_xlsx_df = view[display_cols].head(50000)
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                sample_xlsx_df.to_excel(writer, sheet_name="Retail_Sales", index=False)
            buf.seek(0)
            st.download_button(
                "Download Filtered Slice (.xlsx, up to 50k rows)",
                data=buf.getvalue(),
                file_name="filtered_retail_sales.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )

with tab_profile:
    if ensure_non_empty(df):
        st.caption(f"Active Dataset: **`{source_name}`** — **{len(df):,} rows × {len(config.REQUIRED_RETAIL_COLUMNS)} core columns**")
        audit = pd.DataFrame(
            [
                {
                    "Column": c,
                    "Dtype": str(df[c].dtype),
                    "Missing": int(df[c].isna().sum()),
                    "Unique": int(df[c].nunique()),
                    "Sample": str(df[c].iloc[0]) if len(df) else "",
                }
                for c in config.REQUIRED_RETAIL_COLUMNS
                if c in df.columns
            ]
        )
        st.dataframe(audit, width="stretch", hide_index=True)

        st.markdown("**Numeric Summary Statistics**")
        st.dataframe(
            df[["Unit_Price", "Units_Sold", "Total_Sales", "Discount_Percentage", "Revenue", "Stock_On_Hand", "Store_Rating"]].describe().T,
            width="stretch",
        )

with tab_upload:
    st.write("Upload a custom `.csv` or `.xlsx` retail dataset matching the 19-column schema to analyze it live across every page.")
    up = st.file_uploader("Choose retail CSV or Excel file", type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            with st.spinner("Validating and enriching uploaded file..."):
                new_df = read_uploaded_retail_file(up)
            st.success(f"Validated **{up.name}** — **{len(new_df):,}** rows ready!")
            if st.button("Use Uploaded Dataset Across Dashboard", type="primary"):
                st.session_state["uploaded_retail_df"] = new_df
                st.session_state["uploaded_retail_name"] = up.name
                st.rerun()
        except Exception as exc:
            st.error(f"Could not load uploaded file: {exc}")

    if "uploaded_retail_df" in st.session_state and st.session_state["uploaded_retail_df"] is not None:
        if st.button("Revert to Default 73,000-Row Dataset"):
            st.session_state.pop("uploaded_retail_df", None)
            st.session_state.pop("uploaded_retail_name", None)
            st.rerun()
