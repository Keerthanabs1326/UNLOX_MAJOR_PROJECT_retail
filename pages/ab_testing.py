"""Page 6: Module 4 — Statistical A/B Testing Framework."""

from __future__ import annotations

import uuid

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database.db_connection import get_db
from modules.ab_testing import run_ab_test, run_chi_square_test, run_preset_experiments
from utils.helpers import (
    infer_data_source_mode,
    render_kpi_card,
    render_page_header,
    render_section_header,
    safe_read_uploaded_file,
)
from utils.visualization import apply_chart_theme

db = get_db()
content_df = db.fetch_content_dataframe()

render_page_header(
    title="Module 4: A/B Testing Framework",
    subtitle="Run controlled hypothesis tests (Welch's t-test, Mann-Whitney U, Chi-Square) on formats, hooks, caption styles, posting times, and struggle topics with effect sizes and sample-size safeguards.",
    data_source_mode=infer_data_source_mode(content_df),
)

if content_df.empty:
    st.warning("No content data available. Seed demo data or upload a CSV first.")
    st.stop()

alpha = st.select_slider("Significance Level (α)", options=[0.01, 0.05, 0.10], value=0.05)

tab_presets, tab_custom, tab_chi, tab_history = st.tabs(
    ["Preset Strategy Experiments", "Custom A/B Builder", "Chi-Square Proportions Test", "Saved Experiment Logs"]
)

with tab_presets:
    render_section_header("Core Hypothesis Comparisons (Active Dataset)")
    results = run_preset_experiments(content_df, alpha=alpha)
    summary_rows = [
        {
            "Experiment": r["experiment_name"],
            "Metric": r["metric_name"],
            "nA / nB": f"{r['sample_size_a']} / {r['sample_size_b']}",
            "Mean A": round(r["mean_a"], 3),
            "Mean B": round(r["mean_b"], 3),
            "Test": r["test_used"],
            "p-value": r["p_value"],
            "Cohen's d": r["effect_size"],
            "Significant": "Yes" if r["is_significant"] else "No",
            "Winner": r["winner"],
        }
        for r in results
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    for r in results:
        with st.expander(f"{r['experiment_name']} — {r['winner']} (p = {r['p_value']:.4f})", expanded=False):
            c1, c2 = st.columns([1.4, 1])
            with c1:
                st.write(f"**Null Hypothesis:** {r['null_hypothesis']}")
                st.write(f"**Alternative Hypothesis:** {r['alt_hypothesis']}")
                st.write(f"**Test Used:** {r['test_used']} | **Statistic:** `{r['statistic']:.4f}` | **p-value:** `{r['p_value']:.6f}`")
                st.write(f"**Effect Size (Cohen's d):** `{r['effect_size']:.3f}` ({r['effect_label']})")
                st.write(f"**Conclusion:** {r['conclusion']}")
                if r.get("warning"):
                    st.warning(r["warning"])
            with c2:
                bar_df = pd.DataFrame(
                    {
                        "Variant": [r["variant_a_label"], r["variant_b_label"]],
                        "Mean": [r["mean_a"], r["mean_b"]],
                    }
                )
                fig = px.bar(
                    bar_df,
                    x="Variant",
                    y="Mean",
                    color="Variant",
                    color_discrete_sequence=["#4F46E5", "#0D9488"],
                    text_auto=".2f",
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(apply_chart_theme(fig, f"Mean {r['metric_name']}", height=240), width="stretch")

with tab_custom:
    render_section_header("Build Your Own Two-Variant Comparison")
    src_mode = st.radio("Experiment Data Source", ["Compare from Active Database", "Upload Experiment CSV / Enter Values"], horizontal=True)

    if src_mode == "Compare from Active Database":
        dim = st.selectbox("Variable to Test", ["content_type", "hook_type", "caption_style", "topic", "platform"])
        unique_vals = sorted(content_df[dim].dropna().unique().tolist())
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            var_a = st.selectbox("Variant A", unique_vals, index=0)
        with cc2:
            var_b = st.selectbox("Variant B", unique_vals, index=min(1, len(unique_vals) - 1))
        with cc3:
            metric = st.selectbox("Target Metric", ["engagement_rate", "shares", "saves", "comments", "retention_rate", "follower_growth", "viral_score"])
        with cc4:
            test_choice = st.selectbox("Statistical Test", ["welch_t", "mann_whitney"], format_func=lambda x: "Welch's t-Test" if x == "welch_t" else "Mann-Whitney U")

        if st.button("Run Custom A/B Test", type="primary"):
            if var_a == var_b:
                st.warning("Please select two different variants to compare.")
            else:
                vals_a = content_df[content_df[dim] == var_a][metric]
                vals_b = content_df[content_df[dim] == var_b][metric]
                res = run_ab_test(vals_a, vals_b, var_a, var_b, metric, test_type=test_choice, alpha=alpha, variable_tested=dim)

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    render_kpi_card("Winner", res["winner"], f"Lift: {res['lift_pct']:+.1f}%", "#10B981" if res["is_significant"] else "#64748B")
                with k2:
                    render_kpi_card("p-value", f"{res['p_value']:.4f}", f"α = {alpha} ({'Significant' if res['is_significant'] else 'Not Sig.'})", "#4F46E5")
                with k3:
                    render_kpi_card("Cohen's d", f"{res['effect_size']:.3f}", res["effect_label"], "#0D9488")
                with k4:
                    render_kpi_card("Sample Sizes", f"{res['sample_size_a']} vs {res['sample_size_b']}", res["test_used"], "#0284C7")
                st.info(res["conclusion"])
                if res.get("warning"):
                    st.warning(res["warning"])

                # Distribution comparison plot
                plot_df = pd.concat(
                    [
                        pd.DataFrame({"Variant": var_a, "Value": vals_a.values}),
                        pd.DataFrame({"Variant": var_b, "Value": vals_b.values}),
                    ],
                    ignore_index=True,
                )
                fig_box = px.box(plot_df, x="Variant", y="Value", color="Variant", points="all", color_discrete_sequence=["#4F46E5", "#0D9488"])
                st.plotly_chart(apply_chart_theme(fig_box, f"{metric} Distribution: {var_a} vs {var_b}", height=360), width="stretch")

                db.save_ab_experiment(
                    {
                        "experiment_id": f"CUSTOM_{uuid.uuid4().hex[:8]}",
                        "experiment_name": res["experiment_name"],
                        "variable_tested": dim,
                        "variant_a_label": var_a,
                        "variant_b_label": var_b,
                        "metric_name": metric,
                        "sample_size_a": res["sample_size_a"],
                        "sample_size_b": res["sample_size_b"],
                        "mean_a": res["mean_a"],
                        "mean_b": res["mean_b"],
                        "test_used": res["test_used"],
                        "statistic": res["statistic"],
                        "p_value": res["p_value"],
                        "effect_size": res["effect_size"],
                        "alpha": alpha,
                        "is_significant": int(res["is_significant"]),
                        "winner": res["winner"],
                        "notes": res["conclusion"],
                        "data_source": infer_data_source_mode(content_df),
                    }
                )
    else:
        st.write("Enter comma-separated numeric observations for each variant OR upload a CSV with `variant` and `value` columns.")
        up_ab = st.file_uploader("Upload Experiment CSV (optional)", type=["csv", "xlsx"])
        txt_a = st.text_input("Variant A values (comma-separated)", value="4.2, 5.1, 4.8, 5.5, 6.0, 5.2, 4.9, 5.8, 5.4, 5.0, 5.7, 6.2")
        txt_b = st.text_input("Variant B values (comma-separated)", value="3.1, 3.6, 4.0, 3.4, 3.9, 4.2, 3.5, 3.8, 4.1, 3.3, 3.7, 3.9")
        lbl_a = st.text_input("Label A", value="Visual Hook")
        lbl_b = st.text_input("Label B", value="Text Hook")
        m_name = st.text_input("Metric Name", value="Engagement Rate (%)")

        if st.button("Run Entered Experiment", type="primary"):
            try:
                if up_ab is not None:
                    udf = safe_read_uploaded_file(up_ab)
                    udf.columns = [str(c).strip().lower() for c in udf.columns]
                    if "variant" in udf.columns and "value" in udf.columns:
                        vars_list = udf["variant"].dropna().unique().tolist()
                        if len(vars_list) >= 2:
                            lbl_a, lbl_b = str(vars_list[0]), str(vars_list[1])
                            va = udf[udf["variant"] == vars_list[0]]["value"].tolist()
                            vb = udf[udf["variant"] == vars_list[1]]["value"].tolist()
                        else:
                            raise ValueError("Uploaded file needs at least 2 distinct values in 'variant'.")
                    else:
                        raise ValueError("CSV must have 'variant' and 'value' columns.")
                else:
                    va = [float(x.strip()) for x in txt_a.split(",") if x.strip()]
                    vb = [float(x.strip()) for x in txt_b.split(",") if x.strip()]

                res = run_ab_test(va, vb, lbl_a, lbl_b, m_name, alpha=alpha)
                st.success(f"**Winner:** {res['winner']} | **p-value:** `{res['p_value']:.4f}` | **Cohen's d:** `{res['effect_size']:.3f}`")
                st.write(res["conclusion"])
            except Exception as exc:
                st.error(f"Could not run experiment: {exc}")

with tab_chi:
    render_section_header("Chi-Square Test for Categorical Rates (e.g., % High Viral Tier)")
    chi_var = st.selectbox("Compare Success Rate By", ["hook_type", "content_type", "platform", "caption_style"])
    opts = sorted(content_df[chi_var].dropna().unique().tolist())
    ca, cb = st.columns(2)
    with ca:
        ga = st.selectbox("Group A", opts, index=0)
    with cb:
        gb = st.selectbox("Group B", opts, index=min(1, len(opts) - 1))
    if st.button("Run Chi-Square Test", type="primary"):
        dfa = content_df[content_df[chi_var] == ga]
        dfb = content_df[content_df[chi_var] == gb]
        res = run_chi_square_test(
            int((dfa["viral_tier"] == "High").sum()), len(dfa),
            int((dfb["viral_tier"] == "High").sum()), len(dfb),
            ga, gb, outcome_name="High Viral Tier", alpha=alpha,
        )
        ck1, ck2, ck3, ck4 = st.columns(4)
        with ck1:
            render_kpi_card(f"{ga} Rate", f"{res['rate_a_pct']:.1f}%", f"n={len(dfa)}", "#4F46E5")
        with ck2:
            render_kpi_card(f"{gb} Rate", f"{res['rate_b_pct']:.1f}%", f"n={len(dfb)}", "#0D9488")
        with ck3:
            render_kpi_card("Chi² / p-value", f"{res['statistic']:.2f}", f"p = {res['p_value']:.4f}", "#0284C7")
        with ck4:
            render_kpi_card("Cramér's V", f"{res['cramers_v']:.3f}", res["winner"], "#7C3AED")
        st.info(res["conclusion"])

with tab_history:
    render_section_header("Saved A/B Experiment History (SQLite)")
    hist = db.fetch_ab_experiments()
    if hist.empty:
        st.info("No saved experiments yet.")
    else:
        st.dataframe(hist, width="stretch", hide_index=True)
