"""
Generates a synthetic e-commerce customer dataset (~20K customers) with RFM
fields plus 15+ engineered behavioral features, and a churn label whose
probability depends realistically on those features (used later to train a
recall-optimized churn model). Also loads the data into a local SQLite DB
so the segmentation and reporting steps can run real SQL queries.
"""

import numpy as np
import pandas as pd
import sqlite3
import os

RNG = np.random.default_rng(11)
N_CUSTOMERS = 20_000

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)


def generate_customers(n=N_CUSTOMERS):
    customer_id = np.arange(1, n + 1)

    # Core RFM
    recency_days = RNG.gamma(shape=2.0, scale=45, size=n).clip(0, 365).round().astype(int)
    frequency = RNG.negative_binomial(4, 0.35, size=n) + 1
    avg_order_value = RNG.gamma(shape=3.0, scale=15, size=n).clip(5, 500).round(2)
    monetary = (frequency * avg_order_value).round(2)

    # Additional engineered behavioral features (15+ total incl. RFM).
    # These are generated as a function of an underlying "engagement" latent
    # variable tied to recency/frequency, so RFM segments show real,
    # statistically meaningful differences in behavior (not just in R/F/M itself).
    recency_z = (recency_days - recency_days.mean()) / recency_days.std()
    frequency_z = (frequency - frequency.mean()) / frequency.std()
    engagement = (-0.6 * recency_z + 0.5 * frequency_z + RNG.normal(0, 0.6, size=n))
    engagement_p = 1 / (1 + np.exp(-engagement))  # squashed 0-1

    tenure_days = RNG.integers(30, 1200, size=n)
    days_since_signup_first_order = RNG.integers(0, 30, size=n)
    num_categories_purchased = RNG.integers(1, 12, size=n)
    return_rate = np.clip(RNG.beta(1.2, 8, size=n) + 0.10 * (1 - engagement_p), 0, 1).round(3)
    discount_usage_rate = RNG.beta(2, 3, size=n).round(3)
    email_open_rate = np.clip(0.15 + 0.55 * engagement_p + RNG.normal(0, 0.08, size=n), 0, 1).round(3)
    app_sessions_last_30d = np.clip(
        RNG.poisson(1 + 6 * engagement_p, size=n), 0, None
    )
    support_tickets_last_90d = RNG.poisson(0.4, size=n)
    avg_days_between_orders = (tenure_days / frequency).round(1)
    wishlist_items = RNG.poisson(2, size=n)
    reviews_written = RNG.poisson(0.6, size=n)
    loyalty_points_balance = RNG.gamma(2, 200, size=n).round(0)
    mobile_app_user = RNG.integers(0, 2, size=n)
    cart_abandon_rate = np.clip(0.55 - 0.35 * engagement_p + RNG.normal(0, 0.08, size=n), 0, 1).round(3)
    payment_failures_last_90d = RNG.poisson(0.15, size=n)

    df = pd.DataFrame({
        "customer_id": customer_id,
        "recency_days": recency_days,
        "frequency": frequency,
        "avg_order_value": avg_order_value,
        "monetary": monetary,
        "tenure_days": tenure_days,
        "days_since_signup_first_order": days_since_signup_first_order,
        "num_categories_purchased": num_categories_purchased,
        "return_rate": return_rate,
        "discount_usage_rate": discount_usage_rate,
        "email_open_rate": email_open_rate,
        "app_sessions_last_30d": app_sessions_last_30d,
        "support_tickets_last_90d": support_tickets_last_90d,
        "avg_days_between_orders": avg_days_between_orders,
        "wishlist_items": wishlist_items,
        "reviews_written": reviews_written,
        "loyalty_points_balance": loyalty_points_balance,
        "mobile_app_user": mobile_app_user,
        "cart_abandon_rate": cart_abandon_rate,
        "payment_failures_last_90d": payment_failures_last_90d,
    })

    # Churn probability: driven mainly by recency (high=bad), low frequency,
    # low engagement (app sessions, email opens), high cart abandon / returns.
    z = (
        0.028 * (df["recency_days"] - 90)
        - 0.35 * (df["frequency"] - 4)
        - 0.55 * (df["app_sessions_last_30d"] - 3)
        - 1.4 * (df["email_open_rate"] - 0.3)
        + 1.6 * (df["cart_abandon_rate"] - 0.4)
        + 1.1 * (df["return_rate"] - 0.15)
        + 0.6 * (df["support_tickets_last_90d"])
        + RNG.normal(0, 1.1, size=n)
    )
    churn_prob = 1 / (1 + np.exp(-z))
    df["churned"] = (RNG.random(n) < churn_prob).astype(int)

    return df


def main():
    df = generate_customers()
    df.to_csv(os.path.join(OUT_DIR, "customers.csv"), index=False)

    db_path = os.path.join(OUT_DIR, "ecommerce_customers.db")
    conn = sqlite3.connect(db_path)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    conn.close()

    print(f"Generated {len(df):,} customers. Churn rate: {df['churned'].mean()*100:.1f}%")
    print(f"Data written to: {OUT_DIR} (CSV + SQLite DB: ecommerce_customers.db)")


if __name__ == "__main__":
    main()
