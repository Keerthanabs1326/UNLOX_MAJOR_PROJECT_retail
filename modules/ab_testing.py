"""Module 4: Statistical A/B Testing Framework.

Supports Independent Welch's t-test, Mann-Whitney U test, and Chi-square
test of independence for categorical proportions, with effect sizes
(Cohen's d / rank-biserial / Cramér's V) and explicit sample-size safeguards.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


MIN_RECOMMENDED_SAMPLE = 10


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled_sd = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled_sd <= 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_sd)


def _interpret_effect_size(d: float) -> str:
    ad = abs(d)
    if ad < 0.2:
        return "Negligible"
    if ad < 0.5:
        return "Small"
    if ad < 0.8:
        return "Medium"
    return "Large"


def run_ab_test(
    values_a: pd.Series | np.ndarray | list[float],
    values_b: pd.Series | np.ndarray | list[float],
    variant_a_label: str,
    variant_b_label: str,
    metric_name: str,
    test_type: str = "welch_t",
    alpha: float = 0.05,
    variable_tested: str = "Content Strategy",
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Execute a rigorous two-group hypothesis test and return complete summary."""
    a = pd.to_numeric(pd.Series(values_a), errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(pd.Series(values_b), errors="coerce").dropna().to_numpy(dtype=float)

    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return {
            "experiment_name": experiment_name or f"{variant_a_label} vs {variant_b_label}",
            "variable_tested": variable_tested,
            "variant_a_label": variant_a_label,
            "variant_b_label": variant_b_label,
            "metric_name": metric_name,
            "sample_size_a": n_a,
            "sample_size_b": n_b,
            "mean_a": round(float(np.mean(a)), 4) if n_a else 0.0,
            "mean_b": round(float(np.mean(b)), 4) if n_b else 0.0,
            "median_a": round(float(np.median(a)), 4) if n_a else 0.0,
            "median_b": round(float(np.median(b)), 4) if n_b else 0.0,
            "std_a": round(float(np.std(a, ddof=1)), 4) if n_a >= 2 else 0.0,
            "std_b": round(float(np.std(b, ddof=1)), 4) if n_b >= 2 else 0.0,
            "test_used": "Insufficient Data",
            "statistic": 0.0,
            "p_value": 1.0,
            "effect_size": 0.0,
            "effect_label": "N/A",
            "alpha": alpha,
            "is_significant": False,
            "winner": "Inconclusive (Insufficient Sample)",
            "lift_pct": 0.0,
            "null_hypothesis": f"H₀: μ({variant_a_label}) = μ({variant_b_label}) for {metric_name}",
            "alt_hypothesis": f"H₁: μ({variant_a_label}) ≠ μ({variant_b_label}) for {metric_name}",
            "conclusion": (
                f"Cannot run a valid statistical test because sample size is too small "
                f"(nA={n_a}, nB={n_b}; minimum 2 per variant required)."
            ),
            "warning": "Insufficient data — collect more observations before drawing conclusions.",
        }

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    med_a, med_b = float(np.median(a)), float(np.median(b))
    std_a, std_b = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    d_val = _cohens_d(a, b)

    if test_type == "mann_whitney":
        stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        test_label = "Mann-Whitney U Test"
    else:
        stat, p_val = stats.ttest_ind(a, b, equal_var=False)
        test_label = "Welch's Independent t-Test"

    stat = float(stat) if np.isfinite(stat) else 0.0
    p_val = float(p_val) if np.isfinite(p_val) else 1.0
    is_sig = bool(p_val < alpha)

    low_sample_warning = ""
    if n_a < MIN_RECOMMENDED_SAMPLE or n_b < MIN_RECOMMENDED_SAMPLE:
        low_sample_warning = (
            f"Caution: small sample size (nA={n_a}, nB={n_b}). "
            f"Results below n={MIN_RECOMMENDED_SAMPLE} per variant have low statistical power."
        )

    if is_sig and not (n_a < 5 or n_b < 5):
        winner = variant_a_label if mean_a > mean_b else variant_b_label
        conclusion = (
            f"Reject H₀ (p = {p_val:.4f} < α = {alpha}). '{winner}' achieves a statistically "
            f"significant higher {metric_name} with a {_interpret_effect_size(d_val).lower()} effect size (Cohen's d = {d_val:.2f})."
        )
    elif is_sig and (n_a < 5 or n_b < 5):
        winner = "Inconclusive (Too Few Samples)"
        conclusion = (
            f"Although p = {p_val:.4f} < α = {alpha}, sample size is too small (nA={n_a}, nB={n_b}) "
            "to reliably declare a winner. Gather at least 10+ posts per variant."
        )
    else:
        winner = "No Significant Winner"
        conclusion = (
            f"Fail to reject H₀ (p = {p_val:.4f} ≥ α = {alpha}). Observed difference in {metric_name} "
            f"between '{variant_a_label}' ({mean_a:.2f}) and '{variant_b_label}' ({mean_b:.2f}) is NOT statistically significant."
        )

    denom = mean_b if abs(mean_b) > 1e-9 else 1.0
    lift_pct = round(((mean_a - mean_b) / abs(denom)) * 100.0, 2)

    return {
        "experiment_name": experiment_name or f"{variant_a_label} vs {variant_b_label}",
        "variable_tested": variable_tested,
        "variant_a_label": variant_a_label,
        "variant_b_label": variant_b_label,
        "metric_name": metric_name,
        "sample_size_a": n_a,
        "sample_size_b": n_b,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "median_a": round(med_a, 4),
        "median_b": round(med_b, 4),
        "std_a": round(std_a, 4),
        "std_b": round(std_b, 4),
        "test_used": test_label,
        "statistic": round(stat, 4),
        "p_value": round(p_val, 6),
        "effect_size": round(d_val, 4),
        "effect_label": _interpret_effect_size(d_val),
        "alpha": alpha,
        "is_significant": is_sig,
        "winner": winner,
        "lift_pct": lift_pct,
        "null_hypothesis": f"H₀: μ({variant_a_label}) = μ({variant_b_label}) for {metric_name}",
        "alt_hypothesis": f"H₁: μ({variant_a_label}) ≠ μ({variant_b_label}) for {metric_name}",
        "conclusion": conclusion,
        "warning": low_sample_warning,
    }


def run_chi_square_test(
    success_a: int,
    total_a: int,
    success_b: int,
    total_b: int,
    variant_a_label: str,
    variant_b_label: str,
    outcome_name: str = "High Viral Tier",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Chi-square test of independence comparing binary success rates across two variants."""
    fail_a = max(0, total_a - success_a)
    fail_b = max(0, total_b - success_b)
    table = np.array([[success_a, fail_a], [success_b, fail_b]])

    if table.sum() == 0 or (table.sum(axis=1) == 0).any() or (table.sum(axis=0) == 0).any():
        return {
            "test_used": "Chi-Square Test",
            "statistic": 0.0,
            "p_value": 1.0,
            "cramers_v": 0.0,
            "rate_a_pct": 0.0,
            "rate_b_pct": 0.0,
            "is_significant": False,
            "winner": "Inconclusive",
            "conclusion": "Contingency table has a zero margin; cannot compute chi-square test.",
        }

    chi2, p_val, _, _ = stats.chi2_contingency(table)
    n = float(table.sum())
    cramers_v = float(np.sqrt(chi2 / n)) if n > 0 else 0.0
    rate_a = (success_a / max(1, total_a)) * 100.0
    rate_b = (success_b / max(1, total_b)) * 100.0
    is_sig = bool(p_val < alpha)
    winner = (variant_a_label if rate_a > rate_b else variant_b_label) if is_sig else "No Significant Winner"

    return {
        "test_used": "Chi-Square Test of Independence",
        "statistic": round(float(chi2), 4),
        "p_value": round(float(p_val), 6),
        "cramers_v": round(cramers_v, 4),
        "rate_a_pct": round(rate_a, 2),
        "rate_b_pct": round(rate_b, 2),
        "is_significant": is_sig,
        "winner": winner,
        "conclusion": (
            f"'{winner}' has a significantly higher {outcome_name} rate ({max(rate_a, rate_b):.1f}% vs {min(rate_a, rate_b):.1f}%, p={p_val:.4f})."
            if is_sig
            else f"No statistically significant difference in {outcome_name} rate ({rate_a:.1f}% vs {rate_b:.1f}%, p={p_val:.4f} ≥ α={alpha})."
        ),
    }


def run_preset_experiments(df: pd.DataFrame, alpha: float = 0.05) -> list[dict[str, Any]]:
    """Run the 5 standard A/B comparisons from the project specification."""
    if df is None or df.empty:
        return []

    experiments: list[dict[str, Any]] = []

    # 1. Short-form vs Long-form
    short_df = df[df["content_type"].isin(["Reel", "Short"])]
    long_df = df[df["content_type"].isin(["Long-Form Video", "Carousel", "Static Post"])]
    experiments.append(
        run_ab_test(
            short_df["engagement_rate"],
            long_df["engagement_rate"],
            "Short-Form (Reel/Short)",
            "Non-Short (Long/Carousel/Static)",
            "engagement_rate",
            test_type="welch_t",
            alpha=alpha,
            variable_tested="Content Format",
            experiment_name="Short-Form vs Long/Static Formats",
        )
    )

    # 2. Visual Hook vs Text Hook
    vis_df = df[df["hook_type"] == "Visual Hook"]
    txt_df = df[df["hook_type"] == "Text Hook"]
    experiments.append(
        run_ab_test(
            vis_df["retention_rate"],
            txt_df["retention_rate"],
            "Visual Hook",
            "Text Hook",
            "retention_rate",
            test_type="welch_t",
            alpha=alpha,
            variable_tested="Hook Style",
            experiment_name="Visual Hooks vs Text Hooks (Retention)",
        )
    )

    # 3. Prime-Time Evening (18-22h) vs Daytime (9-17h)
    eve_df = df[df["posting_hour"].between(18, 22)]
    day_df = df[df["posting_hour"].between(9, 17)]
    experiments.append(
        run_ab_test(
            eve_df["shares"],
            day_df["shares"],
            "Evening (18:00–22:00)",
            "Daytime (09:00–17:00)",
            "shares",
            test_type="mann_whitney",
            alpha=alpha,
            variable_tested="Posting Time",
            experiment_name="Evening Prime-Time vs Daytime (Shares)",
        )
    )

    # 4. Empathetic Story vs Direct Question CTA captions
    story_df = df[df["caption_style"] == "Empathetic Story"]
    q_df = df[df["caption_style"] == "Direct Question CTA"]
    experiments.append(
        run_ab_test(
            story_df["saves"],
            q_df["saves"],
            "Empathetic Story",
            "Direct Question CTA",
            "saves",
            test_type="mann_whitney",
            alpha=alpha,
            variable_tested="Caption Style",
            experiment_name="Empathetic Story vs Question CTA (Saves)",
        )
    )

    # 5. Struggle Topic Comparison: Social Anxiety vs Dating & Relationships
    t1_df = df[df["topic"] == "Social Anxiety"]
    t2_df = df[df["topic"] == "Dating & Relationships"]
    experiments.append(
        run_ab_test(
            t1_df["viral_score"],
            t2_df["viral_score"],
            "Social Anxiety",
            "Dating & Relationships",
            "viral_score",
            test_type="welch_t",
            alpha=alpha,
            variable_tested="Content Topic",
            experiment_name="Social Anxiety vs Dating (Viral Score)",
        )
    )

    return experiments
