"""
Validates that RFM segment differences are statistically meaningful (not noise):
- Chi-square test: segment vs. churn (categorical association)
- ANOVA: segment differences across 3 continuous behavioral metrics
"""

import os
import sqlite3
import pandas as pd
from scipy import stats

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DB_PATH = os.path.join(DATA_DIR, "ecommerce_customers.db")


def load_segmented():
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql("SELECT * FROM customers_segmented", conn)
    except Exception as e:
        raise RuntimeError(
            "Run rfm_segmentation.py first to create the 'customers_segmented' table."
        ) from e
    finally:
        conn.close()
    return df


def chi_square_segment_vs_churn(df):
    contingency = pd.crosstab(df["segment"], df["churned"])
    chi2, p, dof, _ = stats.chi2_contingency(contingency)
    return chi2, p, contingency


def anova_by_segment(df, metric):
    groups = [g[metric].values for _, g in df.groupby("segment")]
    f_stat, p = stats.f_oneway(*groups)
    return f_stat, p


if __name__ == "__main__":
    df = load_segmented()

    chi2, p_chi2, contingency = chi_square_segment_vs_churn(df)
    print("Chi-square test: segment vs. churn")
    print(contingency)
    print(f"chi2 = {chi2:.2f}, p-value = {p_chi2:.6f}  "
          f"({'significant' if p_chi2 < 0.05 else 'not significant'} at p < 0.05)\n")

    metrics = ["app_sessions_last_30d", "email_open_rate", "cart_abandon_rate"]
    print("ANOVA across 3 behavioral metrics by segment:")
    for m in metrics:
        f_stat, p = anova_by_segment(df, m)
        effect = "significant" if p < 0.05 else "not significant"
        print(f"  {m:<24} F = {f_stat:8.2f}   p = {p:.6f}   ({effect})")
