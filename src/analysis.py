"""
Statistical Analysis Module
---------------------------
Conducts statistical analyses on trader performance and sentiment.
Includes descriptive statistics (mean, median, variance, std dev, 95% CI)
and hypothesis tests (ANOVA, Kruskal-Wallis, T-Test, Mann-Whitney U, Levene).
"""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats

logger = logging.getLogger(__name__)

def calculate_confidence_interval(data: pd.Series, confidence: float = 0.95) -> tuple:
    """
    Calculates the confidence interval for the mean of a given data series.
    """
    n = len(data)
    if n <= 1:
        return np.nan, np.nan
    mean = data.mean()
    sem = stats.sem(data, nan_policy="omit")
    margin = sem * stats.t.ppf((1 + confidence) / 2.0, n - 1)
    return mean - margin, mean + margin

def compute_group_statistics(df: pd.DataFrame, target_col: str, group_col: str) -> pd.DataFrame:
    """
    Computes descriptive statistics for a target column grouped by a categorical column.
    Includes Mean, Median, Variance, Std Dev, Count, and 95% Confidence Intervals.
    """
    logger.info(f"Computing descriptive statistics for {target_col} grouped by {group_col}...")
    
    # Custom aggregations
    groups = df.groupby(group_col)
    stats_list = []
    
    for name, group in groups:
        clean_data = group[target_col].dropna()
        n = len(clean_data)
        if n == 0:
            continue
            
        mean = clean_data.mean()
        median = clean_data.median()
        variance = clean_data.var()
        std_dev = clean_data.std()
        ci_lower, ci_upper = calculate_confidence_interval(clean_data)
        
        stats_list.append({
            group_col: name,
            "Count": n,
            "Mean": mean,
            "Median": median,
            "Variance": variance,
            "Std Dev": std_dev,
            "95% CI Lower": ci_lower,
            "95% CI Upper": ci_upper
        })
        
    stats_df = pd.DataFrame(stats_list)
    # Reorder index to follow standard sentiment order if available
    sentiment_order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    stats_df[group_col] = pd.Categorical(stats_df[group_col], categories=sentiment_order, ordered=True)
    stats_df = stats_df.sort_values(by=group_col).reset_index(drop=True)
    
    return stats_df

def run_significance_tests(df: pd.DataFrame, output_dir: Path) -> dict:
    """
    Performs significance testing to compare trading performance (PnL)
    and leverage across sentiment levels. Saves a textual report of findings.
    """
    logger.info("Running hypothesis tests (ANOVA, Kruskal-Wallis, T-Test, Mann-Whitney U)...")
    
    report_lines = []
    report_lines.append("======================================================================")
    report_lines.append("                 STATISTICAL HYPOTHESIS TESTING REPORT                ")
    report_lines.append("======================================================================\n")
    
    # Group data by sentiment
    sentiment_groups = df.groupby("classification")
    sentiment_pnl_data = {name: grp["Closed PnL"].dropna().values for name, grp in sentiment_groups}
    sentiment_lev_data = {name: grp["Leverage"].dropna().values for name, grp in sentiment_groups}
    
    sentiment_classes = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    pnl_arrays = [sentiment_pnl_data[sc] for sc in sentiment_classes if sc in sentiment_pnl_data]
    lev_arrays = [sentiment_lev_data[sc] for sc in sentiment_classes if sc in sentiment_lev_data]
    
    # --- 1. Homoscedasticity (Equal Variance) Test ---
    report_lines.append("--- 1. ASSUMPTION TESTING: EQUAL VARIANCE (Levene's Test) ---")
    report_lines.append("Assumptions:")
    report_lines.append("  - Null Hypothesis (H0): Group variances are equal (homoscedasticity).")
    report_lines.append("  - Alternative Hypothesis (H1): At least one group variance is different.\n")
    
    if len(pnl_arrays) > 1:
        stat_pnl, p_pnl = stats.levene(*pnl_arrays)
        report_lines.append(f"Closed PnL Levene Test statistic: {stat_pnl:.4f}, p-value: {p_pnl:.4e}")
        if p_pnl < 0.05:
            report_lines.append("  Result: REJECT H0. Closed PnL variances are significantly different across sentiments.")
            report_lines.append("  Implication: Use Welch's ANOVA or non-parametric tests rather than standard ANOVA.\n")
        else:
            report_lines.append("  Result: FAIL TO REJECT H0. Variances are equal.\n")
            
    if len(lev_arrays) > 1:
        stat_lev, p_lev = stats.levene(*lev_arrays)
        report_lines.append(f"Leverage Levene Test statistic: {stat_lev:.4f}, p-value: {p_lev:.4e}")
        if p_lev < 0.05:
            report_lines.append("  Result: REJECT H0. Leverage variances are significantly different across sentiments.\n")
        else:
            report_lines.append("  Result: FAIL TO REJECT H0. Variances are equal.\n")

    # --- 2. Normality Discussion ---
    report_lines.append("--- 2. ASSUMPTION TESTING: NORMALITY ---")
    report_lines.append("Note on Normality:")
    report_lines.append("  Realized PnL distributions are notoriously fat-tailed and skewed in cryptocurrency trading.")
    report_lines.append("  While standard Shapiro-Wilk testing on the full dataset (n > 200k) will reject normality ")
    report_lines.append("  due to large sample size sensitivity, we invoke the Central Limit Theorem (CLT) to justify ")
    report_lines.append("  using parametric tests for sample means. We also run non-parametric alternatives ")
    report_lines.append("  (Kruskal-Wallis, Mann-Whitney U) that do not assume normality to verify our findings.\n")

    # --- 3. Overall Performance Differences (ANOVA & Kruskal-Wallis) ---
    report_lines.append("--- 3. COMPARISON OF MEANS/MEDIANS ACROSS ALL GROUPS ---")
    report_lines.append("Tests:")
    report_lines.append("  - One-Way ANOVA (Parametric: compares means)")
    report_lines.append("  - Kruskal-Wallis Test (Non-parametric: compares median ranks)\n")
    
    # PnL Comparison
    if len(pnl_arrays) > 1:
        f_val, p_anova = stats.f_oneway(*pnl_arrays)
        h_val, p_kruskal = stats.kruskal(*pnl_arrays)
        report_lines.append("Closed PnL Comparison:")
        report_lines.append(f"  - One-way ANOVA: F-value = {f_val:.4f}, p-value = {p_anova:.4e}")
        report_lines.append(f"  - Kruskal-Wallis H-test: H-value = {h_val:.4f}, p-value = {p_kruskal:.4e}")
        if p_kruskal < 0.05:
            report_lines.append("  Result: Significant differences exist in trader PnL across sentiment levels.\n")
        else:
            report_lines.append("  Result: No statistically significant differences in PnL found across sentiment levels.\n")
            
    # Leverage Comparison
    if len(lev_arrays) > 1:
        f_val_l, p_anova_l = stats.f_oneway(*lev_arrays)
        h_val_l, p_kruskal_l = stats.kruskal(*lev_arrays)
        report_lines.append("Leverage Comparison:")
        report_lines.append(f"  - One-way ANOVA: F-value = {f_val_l:.4f}, p-value = {p_anova_l:.4e}")
        report_lines.append(f"  - Kruskal-Wallis H-test: H-value = {h_val_l:.4f}, p-value = {p_kruskal_l:.4e}")
        if p_kruskal_l < 0.05:
            report_lines.append("  Result: Significant differences exist in trader leverage across sentiment levels.\n")
        else:
            report_lines.append("  Result: No statistically significant differences in leverage found.\n")

    # --- 4. Post-hoc Pairwise Comparisons ---
    report_lines.append("--- 4. PAIRWISE COMPARISONS (Specific Sentiment Classes) ---")
    
    # Helper for pairwise comparison
    def compare_pairs(arr1, arr2, name1, name2, metric):
        res = []
        if len(arr1) == 0 or len(arr2) == 0:
            return res
        # Welch's T-test (does not assume equal variance)
        t_stat, t_p = stats.ttest_ind(arr1, arr2, equal_var=False)
        # Mann-Whitney U test (non-parametric)
        u_stat, u_p = stats.mannwhitneyu(arr1, arr2, alternative="two-sided")
        res.append(f"Pairwise comparison of {metric} for [{name1}] vs [{name2}]:")
        res.append(f"  - Welch's T-Test: t-statistic = {t_stat:.4f}, p-value = {t_p:.4e}")
        res.append(f"  - Mann-Whitney U Test: U-statistic = {u_stat:.1f}, p-value = {u_p:.4e}")
        sig_t = "SIGNIFICANT" if t_p < 0.05 else "NOT SIGNIFICANT"
        sig_u = "SIGNIFICANT" if u_p < 0.05 else "NOT SIGNIFICANT"
        res.append(f"  Verdict: Means are {sig_t}, Medians/Distributions are {sig_u}\n")
        return res

    # Comparison 1: Extreme Fear vs Extreme Greed
    if "Extreme Fear" in sentiment_pnl_data and "Extreme Greed" in sentiment_pnl_data:
        report_lines.extend(compare_pairs(
            sentiment_pnl_data["Extreme Fear"], sentiment_pnl_data["Extreme Greed"],
            "Extreme Fear", "Extreme Greed", "Closed PnL"
        ))
        report_lines.extend(compare_pairs(
            sentiment_lev_data["Extreme Fear"], sentiment_lev_data["Extreme Greed"],
            "Extreme Fear", "Extreme Greed", "Leverage"
        ))
        
    # Comparison 2: Fear vs Greed
    if "Fear" in sentiment_pnl_data and "Greed" in sentiment_pnl_data:
        report_lines.extend(compare_pairs(
            sentiment_pnl_data["Fear"], sentiment_pnl_data["Greed"],
            "Fear", "Greed", "Closed PnL"
        ))
        report_lines.extend(compare_pairs(
            sentiment_lev_data["Fear"], sentiment_lev_data["Greed"],
            "Fear", "Greed", "Leverage"
        ))

    # Save to file
    output_path = output_dir / "statistical_test_results.txt"
    with open(output_path, "w") as f:
        f.write("\n".join(report_lines))
        
    logger.info(f"Significance test results saved to {output_path}")
    
    # Return dictionary of p-values for main pipeline reporting
    return {
        "pnl_anova_p": p_anova if "p_anova" in locals() else None,
        "pnl_kruskal_p": p_kruskal if "p_kruskal" in locals() else None,
        "leverage_anova_p": p_anova_l if "p_anova_l" in locals() else None,
        "leverage_kruskal_p": p_kruskal_l if "p_kruskal_l" in locals() else None
    }
