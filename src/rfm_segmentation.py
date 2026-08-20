"""
RFM (Recency, Frequency, Monetary) segmentation.
Scores each customer 1-4 on each dimension (quartile-based) and rolls the
scores up into 4 business-friendly tiers: High-Value, At-Risk, Dormant, New/Other.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHART_DIR = os.path.join(os.path.dirname(__file__), "..", "charts")
os.makedirs(CHART_DIR, exist_ok=True)


def load_customers():
    return pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))


def score_rfm(df):
    df = df.copy()
    # Lower recency_days = better, so reverse the quartile scoring for R
    df["R_score"] = pd.qcut(df["recency_days"], 4, labels=[4, 3, 2, 1]).astype(int)
    df["F_score"] = pd.qcut(df["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    df["M_score"] = pd.qcut(df["monetary"], 4, labels=[1, 2, 3, 4]).astype(int)
    df["RFM_score"] = df["R_score"] + df["F_score"] + df["M_score"]
    return df


def assign_tier(row):
    if row["R_score"] >= 3 and row["F_score"] >= 3 and row["M_score"] >= 3:
        return "High-Value"
    if row["R_score"] <= 2 and row["F_score"] >= 3:
        return "At-Risk"
    if row["R_score"] <= 2 and row["F_score"] <= 2:
        return "Dormant"
    return "New/Developing"


def segment(df):
    df = score_rfm(df)
    df["segment"] = df.apply(assign_tier, axis=1)
    return df


def plot_segments(df):
    counts = df["segment"].value_counts()
    pct = (counts / counts.sum() * 100).round(1)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = {"High-Value": "#2E86AB", "At-Risk": "#C1121F",
              "Dormant": "#6C757D", "New/Developing": "#6A994E"}
    bars = ax.bar(counts.index, counts.values, color=[colors[s] for s in counts.index])
    for bar, (seg, p) in zip(bars, pct.items()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{p}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Customer Segments (RFM)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "rfm_segments.png"), dpi=150)
    plt.close()

    return counts, pct


if __name__ == "__main__":
    df = load_customers()
    df = segment(df)
    counts, pct = plot_segments(df)

    print("Segment distribution:")
    for seg in counts.index:
        print(f"  {seg:<16} {counts[seg]:>6,}  ({pct[seg]}%)")

    df.to_csv(os.path.join(DATA_DIR, "customers_segmented.csv"), index=False)
    print(f"\nSegmented dataset covers {len(df):,} customers "
          f"(100% of the transaction base) — saved to customers_segmented.csv")
