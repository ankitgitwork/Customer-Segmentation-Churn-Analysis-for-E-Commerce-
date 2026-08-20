"""
RFM (Recency, Frequency, Monetary) segmentation.
Quartile boundaries are computed with SQL against the local SQLite DB (using
window functions), scores are assigned in Pandas, and the final segment
distribution is read back out with a SQL GROUP BY query.
"""

import os
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHART_DIR = os.path.join(os.path.dirname(__file__), "..", "charts")
os.makedirs(CHART_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "ecommerce_customers.db")

QUARTILE_QUERY = """
WITH ranked AS (
    SELECT
        customer_id,
        recency_days,
        frequency,
        monetary,
        NTILE(4) OVER (ORDER BY recency_days DESC) AS r_quartile,
        NTILE(4) OVER (ORDER BY frequency ASC)     AS f_quartile,
        NTILE(4) OVER (ORDER BY monetary ASC)      AS m_quartile
    FROM customers
)
SELECT * FROM ranked;
"""

SEGMENT_SUMMARY_QUERY = """
SELECT segment, COUNT(*) AS customer_count,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers_segmented), 1) AS pct
FROM customers_segmented
GROUP BY segment
ORDER BY customer_count DESC;
"""


def load_customers():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM customers", conn)
    conn.close()
    return df


def score_rfm_via_sql(conn):
    """Runs the NTILE-based quartile query in SQLite and returns R/F/M scores per customer."""
    rfm = pd.read_sql(QUARTILE_QUERY, conn)
    # r_quartile was ordered by recency DESC (worst first), so quartile 4 = most recent = best -> R_score 4
    rfm["R_score"] = rfm["r_quartile"]
    rfm["F_score"] = rfm["f_quartile"]
    rfm["M_score"] = rfm["m_quartile"]
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]
    return rfm[["customer_id", "R_score", "F_score", "M_score", "RFM_score"]]


def assign_tier(row):
    if row["R_score"] >= 3 and row["F_score"] >= 3 and row["M_score"] >= 3:
        return "High-Value"
    if row["R_score"] <= 2 and row["F_score"] >= 3:
        return "At-Risk"
    if row["R_score"] <= 2 and row["F_score"] <= 2:
        return "Dormant"
    return "New/Developing"


def segment(df):
    conn = sqlite3.connect(DB_PATH)
    rfm_scores = score_rfm_via_sql(conn)
    df = df.merge(rfm_scores, on="customer_id", how="left")
    df["segment"] = df.apply(assign_tier, axis=1)

    # write back to SQLite so we can query the summary with SQL too
    df.to_sql("customers_segmented", conn, if_exists="replace", index=False)
    conn.close()
    return df


def segment_summary_from_sql():
    conn = sqlite3.connect(DB_PATH)
    summary = pd.read_sql(SEGMENT_SUMMARY_QUERY, conn)
    conn.close()
    return summary


def plot_segments(summary_df):
    colors = {"High-Value": "#2E86AB", "At-Risk": "#C1121F",
              "Dormant": "#6C757D", "New/Developing": "#6A994E"}
    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.bar(summary_df["segment"], summary_df["customer_count"],
                   color=[colors[s] for s in summary_df["segment"]])
    for bar, pct in zip(bars, summary_df["pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{pct}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Customer Segments (RFM, via SQL)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "rfm_segments.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    df = load_customers()
    df = segment(df)
    summary = segment_summary_from_sql()
    plot_segments(summary)

    print("Segment distribution (via SQL GROUP BY):")
    print(summary.to_string(index=False))

    df.to_csv(os.path.join(DATA_DIR, "customers_segmented.csv"), index=False)
    print(f"\nSegmented dataset covers {len(df):,} customers "
          f"(100% of the transaction base) — saved to SQLite table 'customers_segmented' "
          f"and customers_segmented.csv")
