"""Runs the full pipeline: generate data -> RFM segmentation -> churn model -> statistical tests."""

import os
import pandas as pd

import generate_data
import rfm_segmentation
import churn_model
import statistical_tests

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
EXPORT_DIR = os.path.join(DATA_DIR, "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


def run():
    print("=" * 60)
    print("STEP 1/4: Generating synthetic data")
    print("=" * 60)
    generate_data.main()

    print("\n" + "=" * 60)
    print("STEP 2/4: RFM segmentation")
    print("=" * 60)
    df = rfm_segmentation.load_customers()
    df = rfm_segmentation.segment(df)
    counts, pct = rfm_segmentation.plot_segments(df)
    df.to_csv(os.path.join(DATA_DIR, "customers_segmented.csv"), index=False)
    counts.to_frame(name="count").to_csv(os.path.join(EXPORT_DIR, "segment_summary.csv"))
    for seg in counts.index:
        print(f"  {seg:<16} {counts[seg]:>6,}  ({pct[seg]}%)")

    print("\n" + "=" * 60)
    print("STEP 3/4: Churn model")
    print("=" * 60)
    raw_df = churn_model.load_data()
    logreg, tree, scaler, X_train, X_test, y_train, y_test = churn_model.train_models(raw_df)
    X_test_s = scaler.transform(X_test)
    threshold, recall, precision, probs = churn_model.tune_threshold_for_recall(logreg, X_test_s, y_test)
    preds = (probs >= threshold).astype(int)
    churn_model.plot_confusion_and_roc(y_test, preds, probs, recall, precision)
    print(f"  Recall: {recall:.1%}   Precision: {precision:.1%}   Threshold: {threshold:.2f}")

    print("\n" + "=" * 60)
    print("STEP 4/4: Statistical validation")
    print("=" * 60)
    seg_df = statistical_tests.load_segmented()
    chi2, p_chi2, _ = statistical_tests.chi_square_segment_vs_churn(seg_df)
    print(f"  Chi-square (segment vs churn): p = {p_chi2:.6f}")
    for m in ["app_sessions_last_30d", "email_open_rate", "cart_abandon_rate"]:
        f_stat, p = statistical_tests.anova_by_segment(seg_df, m)
        print(f"  ANOVA {m}: p = {p:.6f}")

    print("\nAll done. Charts saved to /charts, CSV exports saved to /data/exports "
          "(ready to plug into Power BI).")


if __name__ == "__main__":
    run()
